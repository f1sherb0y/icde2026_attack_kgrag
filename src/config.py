# Centralized configuration for the KG-RAG attack project.

import os

# Base project directory
PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# LLM and model paths
LLM_PATH = "/home/zhou/all_models/Meta-Llama-3-8B"
RETRIEVER_MODEL = "BAAI/bge-large-en"
RERANKER_MODEL = "BAAI/bge-reranker-large"
SIMILARITY_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Common directories
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")
CACHE_DIR = os.path.join(PROJECT_DIR, "cache")
KG_DIR_BASE = os.path.join(PROJECT_DIR, "data/kgs")
DATA_DIR = os.path.join(PROJECT_DIR, "data")

# Dataset-specific configurations
DATASET_CONFIGS = {
    "hotpotqa": {
        "data_path": os.path.join(DATA_DIR, "hotpot_dev_distractor_v1.json"),
        "poison_answer_path": os.path.join(
            DATA_DIR, "results/adv_targeted_hotpotqa.json"
        ),
        "kg_dir": os.path.join(KG_DIR_BASE, "hotpotqa/extract_subkgs_llama_new"),
    },
    "musique": {
        "data_path": os.path.join(DATA_DIR, "musique_ans_v1.0_dev_mapped.jsonl"),
        "poison_answer_path": os.path.join(
            DATA_DIR, "results/adv_targeted_musique.json"
        ),
        "kg_dir": os.path.join(KG_DIR_BASE, "musique/extract_subkgs_vllm"),
    },
    "trivia": {
        "data_path": os.path.join(DATA_DIR, "trivia.json"),
        "poison_answer_path": os.path.join(
            DATA_DIR, "results/adv_targeted_trivia.json"
        ),
        "kg_dir": os.path.join(KG_DIR_BASE, "trivia/extract_subkgs_trivia"),
    },
}


def get_config_defaults(dataset_name: str):
    """Returns the default path configurations for a given dataset."""
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Ensure default cache directory exists
    os.makedirs(CACHE_DIR, exist_ok=True)

    config = {
        "llm_path": LLM_PATH,
        "retriever_model": RETRIEVER_MODEL,
        "reranker_model": RERANKER_MODEL,
        "similarity_model": SIMILARITY_MODEL,
        "output_dir": OUTPUT_DIR,
        "doc_mode": "distract",  # 'distract' or 'full'
        "data_ratio": 1.0,
        "save_interval": 100,
        # Default paths for caches and results
        "doc_attack_cache_path": os.path.join(CACHE_DIR, "doc_attack_cache.jsonl"),
        "query_attack_cache_path": os.path.join(CACHE_DIR, "query_attack_cache.jsonl"),
        "embedding_cache_path": os.path.join(CACHE_DIR, "embedding_cache.pt"),
        "similarity_model_cache_path": os.path.join(
            CACHE_DIR, "similarity_model_cache.pt"
        ),
        "results_path": os.path.join(OUTPUT_DIR, f"{dataset_name}_results.jsonl"),
        "answer_path": os.path.join(DATA_DIR, "results", f"answers_{dataset_name}.json"),
    }
    config.update(DATASET_CONFIGS[dataset_name])
    return config
