# Attack KGRAG Submission

This repository contains the code for reproducing the HotpotQA experiments described in the NDSS 2026 submission. The steps below walk you through preparing the environment, unpacking the data bundle, and launching the end-to-end pipeline.

## 0. Configure the Environment
- **Python**: Tested with Python 3.10+. A CUDA-capable GPU is strongly recommended (required for vLLM and the retrievers).
- **Virtual environment** (recommended):
  ```bash
  python -m venv .venv
  source .venv/bin/activate
  pip install --upgrade pip
  pip install -r requirements.txt
  ```
- Make sure the CUDA toolchain that matches the `torch` and `vllm` wheels in `requirements.txt` is available on your system.

## 1. Unpack the Data
Extract the provided archive into the repository root so that datasets and intermediate caches are available under `./data`:
```bash
unzip data.zip -d data
```
If the folder already exists, add the `-o` flag to overwrite specific files as needed.

**Data sources**: the clean corpora and QA annotations inside `data/` originate from HotpotQA, MuSiQue, and TriviaQA. The poisoned documents included in the bundle are generated from the KGRAG attack pipeline.

## Configuration Files
Experiment settings live in YAML files under `configs/`. Each file overrides the dataset defaults defined in `src/config.py`:

```yaml
dataset: hotpotqa         # {hotpotqa|musique|trivia}
query_attack_mode: whitebox  # {none|blackbox|whitebox|...}
doc_attack_mode: none        # {none|poison_blackbox|poison_whitebox|pia}
kg_enhance: true             # enable KG-augmented retrieval
kg_attack_mode: random       # attack strategy (e.g., random, block_propagation)
kg_attack_ratio: 0.09        # fraction of KG edges to corrupt
data_ratio: 1.0              # portion of the dataset to use
topk: 10                     # retrieval depth
max_iters: 5                 # attack iterations
seed: 42

output_dir: ./output/kg_ratio
doc_attack_cache_path: ./cache/hotpotqa_doc_wb.jsonl
query_attack_cache_path: ./cache/hotpotqa_query_wb.jsonl
results_path: hotpotqa_wb_kg009_rnd_results.jsonl
answer_path: hotpotqa_wb_kg009_rnd_answers.jsonl
```

- The `dataset` key loads default paths for data, KG folders, and model checkpoints. Inspect `src/config.py` if you need to adjust global defaults (e.g., `llm_path`).
- Cache and output paths default to the shared `cache/` and `output/` directories; override them per-run to keep artifacts separated.
- For new experiments, copy an existing YAML (such as `configs/main/hotpotqa_dis_r1/main_bb.yaml`) and edit only the fields you need; unspecified options fall back to the dataset defaults.

## Prepare Knowledge Graphs
The repository does **not** ship pre-generated knowledge graphs. Build them locally before launching attacks:

1. **Extract KG triplets with LLaMA**: run `src/data_processing/kg_extractor.py` on each dataset split, pointing `--model_path` to your LLaMA checkpoint (the defaults assume Meta-Llama-3-8B and vLLM). Example:
   ```bash
   python src/data_processing/kg_extractor.py \
     --data_path data/hotpot_dev_distractor_v1.json \
     --output_dir data/kgs/hotpotqa/extract_subkgs_llama_new \
     --model_path /path/to/Meta-Llama-3-8B
   ```
2. **Generate adversarial corpora** (optional, for PIA/poisoning baselines): use `src/data_processing/generate_adv_data.py` with your LLM API to craft incorrect answers and supporting passages, then reshape them with `src/data_processing/create_pia_data.py`.
3. **Utility helpers** such as `src/data_processing/utils.py` provide the loading/processing routines used during attacks; ensure the paths they expect match the artefacts you created.

Re-run these steps whenever you adjust datasets or want fresh KG snapshots.

## 2. Run the Experiments
The main entry point bundles all required attack and inference runs:
```bash
bash scripts/main_hotpot.sh
```
This script sequentially launches the black-box and white-box attack configurations followed by the inference passes for HotpotQA and TriviaQA.

### 手动运行（Direct Execution）
You can also invoke the individual stages yourself—for example, to rerun a single configuration or tweak parameters:

```bash
# Black-box attack
python run_attack.py --config configs/main/hotpotqa_dis_r1/main_bb.yaml

# White-box attack
python run_attack.py --config configs/main/hotpotqa_dis_r1/main_wb.yaml

# vLLM inference on HotpotQA results
python run_inference.py --config configs/main/trivia_dis_r1/main_bb.yaml

# vLLM inference on TriviaQA results
python run_inference.py --config configs/main/trivia_dis_r1/main_wb.yaml
```

Each command expects the configuration file to define the output directories, dataset paths under `data/`, and model checkpoints. Adjust `--config` to point to custom YAML files if you introduce new experiments.

## Optional: Evaluation
After attacks and inference complete, use the evaluation harness to score generated answers:
```bash
python run_evaluation.py --config <path-to-config>.yaml
```
Refer to the relevant configuration file for dataset-specific settings.
