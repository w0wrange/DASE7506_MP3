# Reproduction Guide — DASE7506 MP3 SQL Repair Agent

Student ID: `3036802038`
Route: Approved Live Local LLM + LoRA Adapter (`Qwen/Qwen3-0.6B` base revision `c1899de289a04d12100db370d81485cdf75e47ca` + LoRA A/B adapter `r=32, lora_alpha=64`, total unmerged parameters `616,235,008`)

## 1. Environment & Model Provisioning (Offline Linux)

From the extracted official `MP3_SQL_student_package` root directory containing `mp3_sql/`:
1. Extract `mp3-submission-3036802038.zip` so `submission/` sits at `./submission/`.
2. Extract `mp3-adapter-3036802038.zip` into `./adapter/` (containing `adapter_model.safetensors` and `adapter_config.json`).
3. Install dependencies and provision the unmodified declared base model before running offline:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r submission/requirements-model.txt
python -m mp3_sql.check_data

python -c '
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Qwen/Qwen3-0.6B",
    revision="c1899de289a04d12100db370d81485cdf75e47ca",
    local_dir="models/qwen3-0.6b",
)
'
```

> **Note for macOS users:** Unmodified `mp3_sql/sqlite_tool.py` invokes `resource.setrlimit(RLIMIT_AS, 256 MiB)` inside worker subprocesses, which raises `ValueError: current limit exceeds maximum limit` on macOS. All official prediction and scoring runs were executed on offline Linux (`python:3.11-slim`, `--network none`, 4 CPU threads).

## 2. Exact Offline Loading & Evaluation Commands

The agent loads weights locally once and reuses them across tasks using `local_files_only=True`, `trust_remote_code=False`, `use_safetensors=True`, and `PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)`:

```bash
export PYTHONPATH="$PWD/submission"
export MP3_BASE_MODEL="$PWD/models/qwen3-0.6b"
export MP3_ADAPTER_DIR="$PWD/adapter"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

MP3_LLM_LOG=outputs/llm_completions_val.jsonl python -m mp3_sql.predict \
  --split validation --method submission/submission.py \
  --checkpoint submission/config.json --workers 1 --output outputs/validation.json
python -m mp3_sql.score --split validation \
  --predictions outputs/validation.json --output outputs/validation-score.json

MP3_LLM_LOG=outputs/llm_completions_test.jsonl python -m mp3_sql.predict \
  --split test --method submission/submission.py \
  --checkpoint submission/config.json --workers 1 --output outputs/test.json
python -m mp3_sql.score --split test \
  --predictions outputs/test.json --output outputs/test-score.json
```

## 3. Expected Official Linux 4-CPU-Thread Results

- **Validation (`n=120`):** `correct = 106`, `accuracy = 88.3333%`, `mean_tool_calls = 5.6167`, `predict wall = 1673.06 s`, `user CPU = 6549.07 s`, `sys CPU = 18.34 s`, `peak RSS = 3,346,016 KiB (3.19 GiB)`, `scoring_seconds = 3.73 s`, `llm_calls = 245` (`max 4/task`).
- **Test (`n=240`):** `correct = 202`, `accuracy = 84.1667%`, `mean_tool_calls = 5.6458`, `prediction_seconds = 2585.69 s`, `scoring_seconds = 5.00 s`, `llm_calls = 483` (`max 6/task`, `6,664` completion tokens).
- **Official Unmodified Hashes:**
  - `scorer_sha256`: `87870af26173fbe6d8994e4de179fb272ef1fadf7dcaafc2e7b4c814c61ec95b`
  - `executor_sha256`: `4ecc3839728d68bd83f0d2a52cdd8392fd76dbaec3e54a19422118dee587b471`
