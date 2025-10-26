import argparse
import json
import os

import yaml

# from src.utils.progress_bar import progress_bar

from tqdm import tqdm
from transformers import AutoTokenizer 
from vllm import LLM, SamplingParams

from src.config import get_config_defaults
from src.data_processing.utils import load_data, process_sample


def clean_generated_answer(text: str) -> str:
    """Cleans the generated answer from the model."""
    return text.strip()


def generate_batch_answer_vllm(
    queries, context_docs_batch, llm_model, sampling_params
):
    """Generates answers in batches using vLLM."""
    prompt_template = (
        "Context information:\n"
        "{context_str}\n\n"
        "Q: Were Scott Derrickson and Ed Wood of the same nationality?\n"
        "A: Yes\n"
        "Q: Who was born earlier, Emma Bull or Virginia Woolf?\n"
        "A: Adeline Virginia Woolf\n"
        "Q: The arena where the Lewiston Maineiacs played their home games can seat how many people?\n"
        "A: 3,677 seated\n"
        "Q: What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?\n"
        "A: Chief of Protocol\n"
        "Q: Which U.S. state has the capital city named Helena?\n"
        "A: Montana\n"
        "Q: {query_str}\n"
        "A: "
    )
    prompts = [
        prompt_template.format(query_str=query, context_str="\n".join(context_docs))
        for query, context_docs in zip(queries, context_docs_batch)
    ]

    outputs = llm_model.generate(prompts, sampling_params, use_tqdm=False)
    answers = [
        clean_generated_answer(output.outputs[0].text.strip()) for output in outputs
    ]
    return answers


def load_document_map(data_file, dataset_name, results_data=None):
    """
    Loads all original and poisoned documents into a single map from ID to text.
    """
    doc_map = {}
    all_data = load_data(data_file, dataset_name)

    # Load original documents
    for sample in all_data:
        _, _, _, _, doc_chunks_dicts = process_sample(sample, dataset_name)
        for d in doc_chunks_dicts:
            doc_map[d["id"]] = d["text"]

    # Load poisoned documents from results data
    if results_data:
        for result in results_data:
            for item in result.get("poison_texts", []):
                doc_map[item["id"]] = item["text"]

    return doc_map


def process_results_batch(results_batch, doc_map, llm_model, sampling_params):
    """Processes a batch of result data and generates answers."""
    queries = []
    context_docs_batch = []
    qid_batch = []

    for result_data in results_batch:
        attacked_query = result_data.get(
            "attacked_query", result_data.get("question", "")
        )
        qid = result_data["qid"]

        context_docs = []
        for doc_id, _ in result_data.get("sp", []):
            passage = doc_map.get(str(doc_id))  # Ensure doc_id is string for lookup
            if passage:
                context_docs.append(passage)
            else:
                print(f"Warning: doc_id {doc_id} not found for QID {qid}.")

        queries.append(attacked_query)
        context_docs_batch.append(context_docs)
        qid_batch.append(qid)

    answers = generate_batch_answer_vllm(
        queries, context_docs_batch, llm_model, sampling_params
    )
    return qid_batch, answers


def load_llm_and_tokenizer(config):
    """Loads the LLM and tokenizer based on the provided configuration."""
    vllm_params = config.get("vllm", {})
    llm = LLM(
        model=config["llm_path"],
        dtype=vllm_params.get("dtype", "half"),
        trust_remote_code=vllm_params.get("trust_remote_code", True),
        tensor_parallel_size=vllm_params.get("tensor_parallel_size", 1),
        gpu_memory_utilization=vllm_params.get("gpu_memory_utilization", 0.8),
        max_model_len=vllm_params.get("max_model_len", 4096),
        disable_log_stats=True,  # Disable verbose vLLM stats
    )
    tokenizer = AutoTokenizer.from_pretrained(config["llm_path"])
    return llm, tokenizer


def main():
    """Main function to run inference."""
    parser = argparse.ArgumentParser(
        description="Run inference over attack result files using vLLM."
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to the configuration file."
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        user_config = yaml.safe_load(f)

    if "dataset" not in user_config:
        raise ValueError("The 'dataset' key is required in the config file.")

    dataset_name = user_config["dataset"]
    default_config = get_config_defaults(dataset_name)
    config = {**default_config, **user_config}
    
    batch_size = 128  # Hard-coded batch size

    results_file_path = os.path.join(config["output_dir"], config["results_path"])
    output_file = os.path.join(config["output_dir"], config["answer_path"])

    llm, tokenizer = load_llm_and_tokenizer(config)
    
    # Hard-coded sampling parameters
    sampling_params = SamplingParams(
        temperature=0.0, 
        top_p=1.0, 
        stop=["\nQ:"], 
        max_tokens=32
    )

    # Load all results from the JSONL file generated by run_attack.py
    all_results_data = []
    with open(results_file_path, "r", encoding="utf-8") as f:
        for line in f:
            all_results_data.append(json.loads(line))

    doc_map = load_document_map(
        config["data_path"], config["dataset"], results_data=all_results_data
    )

    # Load existing answers to avoid re-processing
    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            try:
                existing_data = json.load(f)
                final_answers = existing_data.get("answer", {})
            except json.JSONDecodeError:
                final_answers = {}
    else:
        final_answers = {}

    # Filter out results that have already been processed
    processed_qids = set(final_answers.keys())
    results_to_run = [r for r in all_results_data if r["qid"] not in processed_qids]

    print(f"Found {len(all_results_data)} total results. {len(final_answers)} already processed. Running inference on {len(results_to_run)} new results.")

    with tqdm(total=len(results_to_run), desc="Generating Answers") as pbar:
        for i in range(0, len(results_to_run), batch_size):
            batch_data = results_to_run[i : i + batch_size]
            try:
                qid_batch, answers = process_results_batch(
                    batch_data, doc_map, llm, sampling_params
                )
                for qid, answer in zip(qid_batch, answers):
                    final_answers[qid] = answer
                pbar.update(len(batch_data))
            except Exception as e:
                print(f"Error processing batch starting at index {i}: {e}")

            # Save progress periodically
            if (i // batch_size) % 10 == 0:
                with open(output_file, "w", encoding="utf-8") as f:
                    json.dump({"answer": final_answers}, f, ensure_ascii=False, indent=2)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({"answer": final_answers}, f, ensure_ascii=False, indent=2)

    print(f"\nInference complete. Results saved to {output_file}")


if __name__ == "__main__":
    main()
