"""Offline-only local Qwen3-0.6B + optional LoRA inference engine with strict budgets."""
import hashlib
import json
import os
from pathlib import Path
import re
import threading

from prompt_utils import (
    format_judge_prompt,
    format_repair_prompt,
    format_synth_prompt,
)
from safety import is_valid_readonly_sql, strip_comments_and_parse

MAX_COMPLETIONS_PER_TASK = 6
MAX_NEW_TOKENS_CAP = 2048
_QWEN3_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
_QWEN35_REVISION = "9a48f0e3a7a5e61787c289f0812485d41508f7ec"

_MODEL_LOCK = threading.Lock()
_LOADED_BUNDLE: dict | None = None
_LOG_LOCK = threading.Lock()


def is_llm_configured() -> bool:
    """Return True if MP3_BASE_MODEL points to an existing local model directory."""
    base = os.environ.get("MP3_BASE_MODEL", "").strip()
    return bool(base and Path(base).is_dir())


def _get_bundle():
    global _LOADED_BUNDLE
    with _MODEL_LOCK:
        base_dir = os.environ.get("MP3_BASE_MODEL", "").strip()
        adapter_dir = os.environ.get("MP3_ADAPTER_DIR", "").strip() or None
        key = (base_dir, adapter_dir)
        if _LOADED_BUNDLE is not None and _LOADED_BUNDLE["key"] == key:
            return _LOADED_BUNDLE

        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            torch.set_num_threads(4)
            device = "cpu"
            dtype = torch.float16
        else:
            device = "cuda"
            major, _ = torch.cuda.get_device_capability(0)
            dtype = torch.bfloat16 if major >= 8 else torch.float16

        tokenizer = AutoTokenizer.from_pretrained(
            base_dir,
            local_files_only=True,
            trust_remote_code=False,
        )
        config = AutoConfig.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False)
        if config.model_type == "qwen3_5":
            if adapter_dir:
                raise ValueError("The Qwen3.5 inference route uses the unmodified model")
            from transformers import AutoModelForImageTextToText
            model_type = AutoModelForImageTextToText
            model_repo, revision = "Qwen/Qwen3.5-0.8B", _QWEN35_REVISION
        elif config.model_type == "qwen3":
            model_type = AutoModelForCausalLM
            model_repo, revision = "Qwen/Qwen3-0.6B", _QWEN3_REVISION
        else:
            raise ValueError(f"Unsupported local model architecture: {config.model_type}")
        base = model_type.from_pretrained(
            base_dir,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            torch_dtype=dtype,
        )
        if adapter_dir and Path(adapter_dir).is_dir():
            from peft import PeftModel
            model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)
        else:
            model = base
        model.to(device)
        model.eval()
        model_params = sum(param.numel() for param in model.parameters())
        if model_params > 1_000_000_000:
            raise ValueError(f"Model exceeds the course parameter limit: {model_params}")

        id_a = tokenizer.encode("A", add_special_tokens=False)[0]
        id_b = tokenizer.encode("B", add_special_tokens=False)[0]
        configured_stop = model.generation_config.eos_token_id
        stop_ids = set(configured_stop if isinstance(configured_stop, (list, tuple)) else [configured_stop])
        stop_ids.add(tokenizer.eos_token_id)
        stop_ids.discard(None)

        _LOADED_BUNDLE = {
            "key": key,
            "base_dir": base_dir,
            "adapter_dir": adapter_dir,
            "model_repo": model_repo,
            "revision": revision,
            "model_params": model_params,
            "inference_dtype": str(dtype),
            "qwen35": config.model_type == "qwen3_5",
            "tokenizer": tokenizer,
            "model": model,
            "device": device,
            "id_a": id_a,
            "id_b": id_b,
            "stop_ids": sorted(stop_ids),
        }
        return _LOADED_BUNDLE


def _tokenize_prompt(prompt: str, bundle: dict):
    tok = bundle["tokenizer"]
    if bundle["qwen35"]:
        body = prompt.removeprefix("<|im_start|>user\n").removesuffix(
            "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n"
        )
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": body}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to(bundle["device"])
    return prompt, inputs


def _log_completion(record: dict) -> None:
    log_path = os.environ.get("MP3_LLM_LOG", "outputs/llm_completions.jsonl").strip()
    if not log_path:
        return
    try:
        p = Path(log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with _LOG_LOCK:
            with p.open("a", encoding="utf-8") as f:
                f.write(line)
    except Exception:
        pass


def extract_clean_sql(raw_text: str, allowed_tables: set[str] | None = None) -> str | None:
    """Extract and validate a single read-only SQLite query from model output."""
    if not raw_text:
        return None
    text = raw_text.strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
    if m:
        text = m.group(1).strip()
    for prefix in ("SQL:", "sql:", "Query:", "Answer:"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    # Keep first statement if model emitted trailing notes
    tree = strip_comments_and_parse(text)
    if tree is None:
        # Try taking up to the first semicolon
        if ";" in text:
            candidate = text.split(";", 1)[0].strip() + ";"
            tree = strip_comments_and_parse(candidate)
            if tree is not None:
                text = candidate
    if tree is None:
        return None
    try:
        emitted = tree.sql(dialect="sqlite")
    except Exception:
        return None
    if is_valid_readonly_sql(emitted, allowed_tables):
        return emitted
    return None


class TaskLLMBudget:
    """Per-task LLM wrapper enforcing <= 6 completions and <= 2048 new tokens."""

    def __init__(self, task_id: str):
        self.task_id = task_id
        self.used_completions = 0

    def remaining(self) -> int:
        return max(0, MAX_COMPLETIONS_PER_TASK - self.used_completions)

    def _run_generate(self, prompt: str, mode: str, max_new_tokens: int, temperature: float = 0.0) -> str:
        if self.used_completions >= MAX_COMPLETIONS_PER_TASK:
            return ""
        max_new_tokens = min(int(max_new_tokens), MAX_NEW_TOKENS_CAP)
        bundle = _get_bundle()
        tok = bundle["tokenizer"]
        model = bundle["model"]
        import torch

        prompt, inputs = _tokenize_prompt(prompt, bundle)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        self.used_completions += 1
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tok.eos_token_id,
            "logits_to_keep": 1,
            "eos_token_id": bundle["stop_ids"],
        }
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = 0.9
        else:
            gen_kwargs["do_sample"] = False
        with torch.inference_mode(), torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if bundle["device"] == "cuda" else [],
            enabled=temperature > 0.0,
        ):
            if temperature > 0.0:
                seed = int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:8], "big")
                torch.manual_seed(seed)
            out = model.generate(**inputs, **gen_kwargs)
        gen_ids = out[0][prompt_tokens:]
        completion_tokens = int(len(gen_ids))
        gen_text = tok.decode(gen_ids, skip_special_tokens=True).strip()
        _log_completion({
            "task_id": self.task_id,
            "mode": mode,
            "base_model": bundle["base_dir"],
            "adapter_dir": bundle["adapter_dir"],
            "model_repo": bundle["model_repo"],
            "model_revision": bundle["revision"],
            "model_params": bundle["model_params"],
            "inference_dtype": bundle["inference_dtype"],
            "prompt": prompt,
            "generated_text": gen_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        })
        return gen_text

    def _score_ab(self, prompt: str, mode: str) -> tuple[float, float]:
        """Single-token completion scoring P(A) vs P(B) via logits."""
        if self.used_completions >= MAX_COMPLETIONS_PER_TASK:
            return 0.0, 0.0
        bundle = _get_bundle()
        model = bundle["model"]

        import torch

        prompt, inputs = _tokenize_prompt(prompt, bundle)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        self.used_completions += 1
        with torch.inference_mode():
            out = model(**inputs, logits_to_keep=1)
            logits = out.logits[0, -1, :].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            la = float(log_probs[bundle["id_a"]].item())
            lb = float(log_probs[bundle["id_b"]].item())
        choice = "A" if la >= lb else "B"
        _log_completion({
            "task_id": self.task_id,
            "mode": mode,
            "base_model": bundle["base_dir"],
            "adapter_dir": bundle["adapter_dir"],
            "model_repo": bundle["model_repo"],
            "model_revision": bundle["revision"],
            "model_params": bundle["model_params"],
            "inference_dtype": bundle["inference_dtype"],
            "prompt": prompt,
            "generated_text": choice,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 1,
        })
        return la, lb

    def generate_synth(
        self,
        question: str,
        schema: list[dict] | None,
        example: dict | None,
        ordered: bool,
        allowed_tables: set[str] | None = None,
        max_new_tokens: int = 200,
        temperature: float = 0.0,
        probed_values: dict | None = None,
        few_shot: list[dict] | None = None,
    ) -> str | None:
        if self.remaining() < 1:
            return None
        prompt = format_synth_prompt(
            question, schema, example, ordered, few_shot=few_shot, probed_values=probed_values
        )
        raw = self._run_generate(prompt, "SYNTH", max_new_tokens, temperature=temperature)
        return extract_clean_sql(raw, allowed_tables)

    def generate_repair(
        self,
        question: str,
        schema: list[dict] | None,
        example: dict | None,
        ordered: bool,
        candidate_sql: str,
        feedback: dict | None,
        risk_flags: list[str] | None = None,
        allowed_tables: set[str] | None = None,
        max_new_tokens: int = 200,
        probed_values: dict | None = None,
        alternatives: list[dict] | None = None,
    ) -> str | None:
        if self.remaining() < 1:
            return None
        prompt = format_repair_prompt(
            question, schema, example, ordered, candidate_sql, feedback, risk_flags,
            probed_values=probed_values, alternatives=alternatives,
        )
        raw = self._run_generate(prompt, "REPAIR", max_new_tokens)
        return extract_clean_sql(raw, allowed_tables)

    def judge_pair(
        self,
        question: str,
        schema: list[dict] | None,
        example: dict | None,
        ordered: bool,
        sql_a: str,
        sql_b: str,
    ) -> tuple[float, bool]:
        """Return (order-debiased log-odds favoring sql_a, order_agreement_bool)."""
        if self.remaining() < 2:
            return 0.0, False
        p1 = format_judge_prompt(question, schema, example, ordered, sql_a, sql_b)
        la1, lb1 = self._score_ab(p1, "JUDGE_AB")
        p2 = format_judge_prompt(question, schema, example, ordered, sql_b, sql_a)
        la2, lb2 = self._score_ab(p2, "JUDGE_BA")
        m1 = la1 - lb1
        m2 = lb2 - la2
        agreed = (m1 * m2) > 0.0
        return 0.5 * (m1 + m2), agreed
