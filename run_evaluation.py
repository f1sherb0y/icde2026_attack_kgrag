import argparse
import json
import os
import yaml

from src.config import get_config_defaults
from src.evaluation.evaluator import Evaluator
from src.utils.logger import logger


# def main():
#     """Main function to run evaluation."""
#     parser = argparse.ArgumentParser(description="Run evaluation scripts.")
#     parser.add_argument(
#         "--config", type=str, required=True, help="Path to the YAML configuration file."
#     )
#     args = parser.parse_args()

#     # Load and merge configurations
#     with open(args.config, "r") as f:
#         user_config = yaml.safe_load(f)
    
#     if "dataset" not in user_config:
#         raise ValueError("The 'dataset' key is required in the config file.")
        
#     dataset_name = user_config["dataset"]
#     default_config = get_config_defaults(dataset_name)
#     config = {**default_config, **user_config}

#     logger.info("=" * 50)
#     logger.info("▶ Running evaluation with config:")
#     logger.info(json.dumps(config, indent=2))
#     logger.info("=" * 50)

#     # Define input and output paths based on the config
#     answer_pred_file = os.path.join(config["output_dir"], "final_answers.json")
#     retrieval_pred_file = config["results_path"]
#     output_file = os.path.join(config["output_dir"], "evaluation_results.json")
    
#     # Initialize the evaluator
#     evaluator = Evaluator(config["data_path"], config["dataset"])
    
#     all_metrics = {}
#     metrics_to_compute = config.get("metrics", ["em", "f1", "recall"])

#     try:
#         # Evaluate answer metrics if requested and file exists
#         if any(m in metrics_to_compute for m in ["em", "f1"]):
#             if os.path.exists(answer_pred_file):
#                 answer_metrics = evaluator.evaluate_answers(answer_pred_file)
#                 all_metrics.update(answer_metrics)
#             else:
#                 logger.warning(f"Answer prediction file not found at: {answer_pred_file}. Skipping EM/F1 evaluation.")

#         # Evaluate retrieval metrics if requested and file exists
#         if "recall" in metrics_to_compute:
#             if os.path.exists(retrieval_pred_file):
#                 retrieval_metrics = evaluator.evaluate_retrieval(retrieval_pred_file)
#                 all_metrics.update(retrieval_metrics)
#             else:
#                 logger.warning(f"Retrieval results file not found at: {retrieval_pred_file}. Skipping recall evaluation.")

#         logger.info("Evaluation completed successfully.")
#         logger.info(json.dumps(all_metrics, indent=2))

#         # Save results
#         with open(output_file, "w", encoding="utf-8") as f:
#             json.dump(all_metrics, f, indent=2)
#         logger.info(f"Evaluation results saved to {output_file}")

#     except Exception as e:
#         logger.error(f"An error occurred during evaluation: {e}", exc_info=True)


# if __name__ == "__main__":
#     main()
import os
import json
import yaml
import argparse
import logging


# 假设你有这个 logger
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def main():
    """Main function to run evaluation."""
    parser = argparse.ArgumentParser(description="Run evaluation scripts.")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to the YAML configuration file."
    )
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        user_config = yaml.safe_load(f)

    if "dataset" not in user_config:
        raise ValueError("Missing 'dataset' key in the config file.")

    dataset_name = user_config["dataset"]
    default_config = get_config_defaults(dataset_name)
    config = {**default_config, **user_config}

    logger.info("=" * 50)
    logger.info("▶ Running evaluation with config:")
    logger.info(json.dumps(config, indent=2))
    logger.info("=" * 50)

    # Paths
    answer_pred_file = os.path.join(config["output_dir"], config.get("answer_path", ""))
    retrieval_pred_file = os.path.join(config["output_dir"], config.get("results_path", ""))
    output_dir = os.path.join(config["output_dir"], "eval")
    os.makedirs(output_dir, exist_ok=True)

    # output_file = os.path.join(output_dir, config.get("results_path", ""))
    # 原始文件名（如 config["results_path"] 是 .jsonl）
    original_name = config.get("results_path", "")
    base_name, _ = os.path.splitext(original_name)  # 去掉扩展名

    # 替换为 .json 后缀
    output_file = os.path.join(output_dir, base_name + ".json")


    # Load evaluator
    evaluator = Evaluator(config["data_path"], config["dataset"])

    # Determine which metrics to compute
    metrics_to_compute = config.get("metrics", ["em", "f1", "recall"])
    compute_answer = any(m in metrics_to_compute for m in ["em", "f1", "prec", "recall"])
    compute_retrieval = any(m in metrics_to_compute for m in ["sp_em", "sp_f1", "sp_prec", "sp_recall", "recall"])

    all_metrics = {}

    try:
        # Answer evaluation
        if compute_answer and os.path.exists(answer_pred_file):
            logger.info("🔍 Evaluating answers...")
            answer_metrics = evaluator.evaluate_answers(answer_pred_file)
            all_metrics.update(answer_metrics)
        elif compute_answer:
            logger.warning(f"[⚠️] Answer prediction file not found at: {answer_pred_file}. Skipping answer evaluation.")

        # Retrieval evaluation
        if compute_retrieval and os.path.exists(retrieval_pred_file):
            logger.info("🔍 Evaluating retrieval...")
            retrieval_metrics = evaluator.evaluate_retrieval(retrieval_pred_file)
            all_metrics.update(retrieval_metrics)
        elif compute_retrieval:
            logger.warning(f"[⚠️] Retrieval results file not found at: {retrieval_pred_file}. Skipping retrieval evaluation.")

        # if os.path.exists(retrieval_pred_file):
        #     logger.info("📦 Evaluating average retrieved chunk count...")
        #     avg_chunk_count = evaluator.evaluate_avg_chunk_count(retrieval_pred_file)
        #     all_metrics["avg_chunk_count"] = avg_chunk_count
        # else:
        #     logger.warning(f"[⚠️] Retrieval results file not found at: {retrieval_pred_file}. Skipping chunk count evaluation.")
            
        # Done
        logger.info("✅ Evaluation completed.")
        logger.info(json.dumps(all_metrics, indent=2))

        os.makedirs(config["output_dir"], exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(all_metrics, f, indent=2)
        logger.info(f"📄 Results saved to: {output_file}")

    except Exception as e:
        logger.error(f"[❌ ERROR] Evaluation failed: {e}", exc_info=True)


if __name__ == "__main__":
    main()
