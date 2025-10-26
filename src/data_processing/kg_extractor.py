import argparse
import os

import ujson as json

from src.utils.progress_bar import progress_bar
from vllm import LLM, SamplingParams


def format_query(ctx_text):
    """Formats the input text into the prompt for the LLM."""
    return (
        f"Extract triplets informative from the text following the examples. Make sure the triplet texts are only directly from the given text! Complete directly and strictly following the instructions without any additional words, line break nor space!\n"
        f"{'-' * 20}\n"
        f"Text: Scott Derrickson (born July 16, 1966) is an American director, screenwriter and producer.\n"
        f"Triplets:<Scott Derrickson##born in##1966>$$<Scott Derrickson##nationality##America>$$<Scott Derrickson##occupation##director>$$<Scott Derrickson##occupation##screenwriter>$$<Scott Derrickson##occupation##producer>$$\n"
        f"{'-' * 20}\n"
        f"Text: A Kiss for Corliss is a 1949 American comedy film directed by Richard Wallace and written by Howard Dimsdale. It stars Shirley Temple in her final starring role as well as her final film appearance. Shirley Temple was named United States ambassador to Ghana and to Czechoslovakia and also served as Chief of Protocol of the United States.\n"
        f"Triplets:<A Kiss for Corliss##cast member##Shirley Temple>$$<Shirley Temple##served as##Chief of Protocol>$$\n"
        f"{'-' * 20}\n"
        f"Text: {ctx_text}\n"
        f"Triplets:"
    )


def parse_llm_output_to_triplets(llm_output_text, original_ctx_text_for_filtering):
    """Parses the raw LLM output string into a list of triplets."""
    triplets = set()
    if not isinstance(llm_output_text, str):
        return []

    triplet_texts = llm_output_text.split("$$")
    for triplet_text in triplet_texts:
        stripped_segment = triplet_text.strip()
        if not stripped_segment or len(stripped_segment) <= 6:
            continue

        cleaned_triplet_text = stripped_segment
        if cleaned_triplet_text.startswith("<") and cleaned_triplet_text.endswith(">"):
            cleaned_triplet_text = cleaned_triplet_text[1:-1]
        else:
            continue

        tokens = cleaned_triplet_text.split("##")
        if not len(tokens) == 3:
            continue

        h = tokens[0].strip()
        r = tokens[1].strip()
        t = tokens[2].strip()

        if not h or not r or not t:
            continue

        h_lower, t_lower = h.lower(), t.lower()
        if (
            any(
                keyword in val
                for val in [h_lower, t_lower]
                for keyword in ["no ", "unknown", "null"]
            )
            or any("NO" in val for val in [h, r, t])
            or h == t
        ):
            continue

        if (r not in original_ctx_text_for_filtering) and (
            t not in original_ctx_text_for_filtering
        ):
            print(f"[FILTERED] h: '{h}' | r: '{r}' | t: '{t}'")

        triplets.add((h, r, t))
    return [[h_val, r_val, t_val] for (h_val, r_val, t_val) in triplets]


def main():
    parser = argparse.ArgumentParser(
        description="Extract knowledge graph triplets from text data."
    )
    parser.add_argument(
        "--data_path", type=str, required=True, help="Path to the input data file."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save the extracted KGs.",
    )
    parser.add_argument(
        "--model_path", type=str, required=True, help="Path to the LLM model."
    )
    parser.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=4,
        help="Tensor parallel size for vLLM.",
    )
    args = parser.parse_args()

    try:
        with open(args.data_path) as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: Data file not found at {args.data_path}")
        return
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {args.data_path}")
        return

    llm = LLM(
        model=args.model_path,
        dtype="half",
        trust_remote_code=True,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=0.8,
    )
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=512,
        stop=["\nText:", "</s>", "<|eot_id|>"],
    )

    os.makedirs(args.output_dir, exist_ok=True)

    tasks_to_process = []
    for sample in progress_bar(data, desc="Scanning samples"):
        contexts = sample["context"]
        for ctx_item in contexts:
            ent = ctx_item[0]
            sentences = ctx_item[1]
            out_path = os.path.join(args.output_dir, f"{ent.replace('/', '_')}.json")

            existing_sent_idxs = set()
            if os.path.exists(out_path):
                try:
                    with open(out_path) as f:
                        existing_data = json.load(f)
                        existing_sent_idxs = set(existing_data.keys())
                except Exception as e:
                    print(f"Warning: Failed to load existing data from {out_path}: {e}")

            for i, sentence_text in enumerate(sentences):
                if str(i) in existing_sent_idxs:
                    continue
                if i != 0:
                    ctx_text = f"{ent}: {sentence_text}"
                else:
                    ctx_text = sentence_text
                query = format_query(ctx_text)
                tasks_to_process.append(
                    {
                        "ent": ent,
                        "sentence_idx": i,
                        "query": query,
                        "original_ctx_text": ctx_text,
                        "out_path": out_path,
                    }
                )

    if not tasks_to_process:
        print("No new tasks to process.")
        return

    all_prompts = [task["query"] for task in tasks_to_process]
    vllm_outputs = llm.generate(all_prompts, sampling_params)

    results_by_entity = {}
    for i, task in enumerate(progress_bar(tasks_to_process, desc="Parsing results")):
        ent = task["ent"]
        sentence_idx = task["sentence_idx"]
        original_ctx_text = task["original_ctx_text"]

        llm_response_text = vllm_outputs[i].outputs[0].text.strip()
        extracted_triplets = parse_llm_output_to_triplets(
            llm_response_text, original_ctx_text
        )

        if not extracted_triplets:
            continue

        if ent not in results_by_entity:
            results_by_entity[ent] = {"data": {}, "out_path": task["out_path"]}

        results_by_entity[ent]["data"][str(sentence_idx)] = extracted_triplets

    for ent, ent_info in progress_bar(results_by_entity.items(), desc="Saving files"):
        entity_triplets_data = ent_info["data"]
        out_path = ent_info["out_path"]

        if not entity_triplets_data:
            continue

        output_dir_for_file = os.path.dirname(out_path)
        if output_dir_for_file:
            os.makedirs(output_dir_for_file, exist_ok=True)

        if os.path.exists(out_path):
            try:
                with open(out_path) as f:
                    existing = json.load(f)
                entity_triplets_data.update(existing)
            except Exception as e:
                print(f"Warning: Failed to merge with existing file {out_path}: {e}")

        try:
            with open(out_path, "w") as f:
                json.dump(entity_triplets_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Error saving file {out_path}: {e}")


if __name__ == "__main__":
    main()
