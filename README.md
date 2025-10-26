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
