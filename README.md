# Attack KGRAG Submission

This repository contains the code for reproducing the HotpotQA experiments described in the NDSS 2026 submission. The steps below walk you through preparing the environment, obtaining the datasets, and launching the end-to-end pipeline.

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

## 1. Download the Data
Create a `data/` directory in the project root and place the official dataset files there:
```bash
mkdir -p data
# Copy or download the following into ./data
#   hotpot_dev_distractor_v1.json
#   musique_ans_v1.0_dev_mapped.jsonl
#   trivia.json
```
Fetch each dataset from its original source (HotpotQA, MuSiQue, TriviaQA) and save them with the filenames above so the default configs can locate them.

**Data sources**: the clean corpora and QA annotations inside `data/` originate from HotpotQA, MuSiQue, and TriviaQA.  
**Important**: the repository ships without any datasets, knowledge graphs, or poisoned documents. You must download the raw data and generate the derived artefacts locally before running the experiments.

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
Use the scripts in `src/data_processing/` to build the KG artefacts that the attack configs expect:

1. **Triplet extraction** (`kg_extractor.py`): runs vLLM with your local LLaMA checkpoint to convert each passage into `<head##relation##tail>` triplets. Supply the dataset file and output directory that matches the config you plan to run:
   ```bash
   python src/data_processing/kg_extractor.py \
     --data_path data/hotpot_dev_distractor_v1.json \
     --output_dir data/kgs/hotpotqa/extract_subkgs_llama_new \
     --model_path /path/to/Meta-Llama-3-8B \
     --tensor_parallel_size 4
   ```
   Repeat for MuSiQue and TriviaQA, pointing `--data_path` and `--output_dir` to the appropriate locations.
2. **Adversarial corpora** (`generate_adv_data.py` → `create_pia_data.py`, optional): if you need fresh poisoned passages, first call `generate_adv_data.py` with your LLM API key to synthesize attack documents, then condense them into the PIA format with `create_pia_data.py`.
3. **Utilities** (`utils.py`): provides the loaders used at run time; ensure the generated directories align with the paths hard-coded in `src/config.py` or overridden in your YAML files.

Re-run the extraction whenever you modify the datasets so that the KG cache stays in sync.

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
