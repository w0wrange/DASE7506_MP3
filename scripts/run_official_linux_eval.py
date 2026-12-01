"""Official 4-CPU-thread offline Linux evaluation & ablation runner for MP3."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path("/work") if Path("/work/mp3_sql").exists() else Path(__file__).resolve().parent.parent


def _measure_single_command(cmd: list[str], extra_env: dict[str, str]) -> dict:
    """Spawn a clean wrapper child that runs one command so RUSAGE_CHILDREN is isolated per phase."""
    wrapper = (
        "import json, os, resource, subprocess, sys, time\n"
        "cmd = json.loads(sys.argv[1])\n"
        "t0 = time.perf_counter()\n"
        "res = subprocess.run(cmd)\n"
        "wall = time.perf_counter() - t0\n"
        "ru = resource.getrusage(resource.RUSAGE_CHILDREN)\n"
        "print('__METRICS__' + json.dumps({\n"
        "  'returncode': res.returncode,\n"
        "  'wall_s': round(wall, 3),\n"
        "  'user_cpu_s': round(ru.ru_utime, 3),\n"
        "  'sys_cpu_s': round(ru.ru_stime, 3),\n"
        "  'peak_rss_kib': int(ru.ru_maxrss),\n"
        "}))\n"
        "sys.exit(res.returncode)\n"
    )
    env = os.environ.copy()
    env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, "-c", wrapper, json.dumps(cmd)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    metrics = None
    for line in proc.stdout.splitlines():
        if line.startswith("__METRICS__"):
            metrics = json.loads(line[len("__METRICS__"):])
    if proc.returncode != 0 or metrics is None:
        print("STDOUT:", proc.stdout[-2000:])
        print("STDERR:", proc.stderr[-2000:])
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")
    return metrics


def _summarize_llm_log(log_path: Path) -> dict:
    if not log_path.exists():
        return {"calls": 0}
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_task = Counter(r["task_id"] for r in rows)
    modes = Counter(r.get("mode", "unknown") for r in rows)
    prompt_toks = sum(int(r.get("prompt_tokens") or 0) for r in rows)
    comp_toks = sum(int(r.get("completion_tokens") or 0) for r in rows)
    max_new = max((int(r.get("completion_tokens") or 0) for r in rows if r.get("mode") in ("SYNTH", "REPAIR")), default=0)
    return {
        "calls": len(rows),
        "tasks_touched": len(by_task),
        "max_completions_per_task": max(by_task.values(), default=0),
        "max_new_tokens_single_gen": max_new,
        "total_prompt_tokens": prompt_toks,
        "total_completion_tokens": comp_toks,
        "modes": dict(modes),
    }


def run_cpu_ablations() -> dict:
    abl_dir = ROOT / "outputs" / "ablations"
    abl_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = json.loads((ROOT / "submission" / "config.json").read_text(encoding="utf-8"))

    variants = {
        "cpu_only_v2": {"use_llm": False},
        "no_repair_no_cleaners": {"use_llm": False, "use_repair_loop": False, "use_cleaners": False},
        "no_cleaners": {"use_llm": False, "use_cleaners": False},
        "no_probe": {"use_llm": False, "use_probe": False},
    }
    results = {}
    for name, flag_overrides in variants.items():
        cfg = json.loads(json.dumps(base_cfg))
        cfg["flags"].update(flag_overrides)
        cfg_path = abl_dir / f"cfg_{name}.json"
        pred_path = abl_dir / f"val_{name}.json"
        score_path = abl_dir / f"val_{name}_score.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        env = {
            "PYTHONPATH": str(ROOT / "submission"),
            "MP3_BASE_MODEL": "",
            "MP3_ADAPTER_DIR": "",
            "OMP_NUM_THREADS": "4",
        }
        pm = _measure_single_command([
            sys.executable, "-m", "mp3_sql.predict",
            "--split", "validation",
            "--method", "submission/submission.py",
            "--checkpoint", str(cfg_path.relative_to(ROOT)),
            "--workers", "1",
            "--output", str(pred_path.relative_to(ROOT)),
        ], env)
        sm = _measure_single_command([
            sys.executable, "-m", "mp3_sql.score",
            "--split", "validation",
            "--predictions", str(pred_path.relative_to(ROOT)),
            "--output", str(score_path.relative_to(ROOT)),
        ], env)
        sc = json.loads(score_path.read_text(encoding="utf-8"))
        c0 = sum(1 for r in sc["per_question"] if r.get("cases") and r["cases"][0].get("passed"))
        results[name] = {
            "correct": sc["correct"],
            "n": sc["n"],
            "accuracy": sc["accuracy"],
            "case0_pass": c0,
            "mean_tool_calls": sc["mean_tool_calls"],
            "predict": pm,
            "score": sm,
        }
        print(f"ABL {name}: {sc['correct']}/{sc['n']} ({sc['accuracy']:.2f}%), case0={c0}, tools={sc['mean_tool_calls']:.2f}, pred={pm['wall_s']}s, score={sm['wall_s']}s", flush=True)
    return results


def run_split_llm(split: str, out_pred: str, out_score: str, log_name: str) -> dict:
    log_path = ROOT / "outputs" / log_name
    if log_path.exists():
        log_path.unlink()
    env = {
        "PYTHONPATH": str(ROOT / "submission"),
        "MP3_BASE_MODEL": str(ROOT / "models" / "qwen3-0.6b"),
        "MP3_ADAPTER_DIR": str(ROOT / "adapter"),
        "MP3_LLM_LOG": str(log_path),
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
    }
    pm = _measure_single_command([
        sys.executable, "-m", "mp3_sql.predict",
        "--split", split,
        "--method", "submission/submission.py",
        "--checkpoint", "submission/config.json",
        "--workers", "1",
        "--output", out_pred,
    ], env)
    print(f"PREDICT {split} DONE: {pm}", flush=True)
    sm = _measure_single_command([
        sys.executable, "-m", "mp3_sql.score",
        "--split", split,
        "--predictions", out_pred,
        "--output", out_score,
    ], env)
    sc = json.loads((ROOT / out_score).read_text(encoding="utf-8"))
    c0 = sum(1 for r in sc["per_question"] if r.get("cases") and r["cases"][0].get("passed"))
    llm_stats = _summarize_llm_log(log_path)
    summary = {
        "correct": sc["correct"],
        "n": sc["n"],
        "accuracy": sc["accuracy"],
        "case0_pass": c0,
        "mean_tool_calls": sc["mean_tool_calls"],
        "scoring_seconds": sc.get("scoring_seconds"),
        "scorer_sha256": sc.get("scorer_sha256"),
        "executor_sha256": sc.get("executor_sha256"),
        "predict": pm,
        "score": sm,
        "llm": llm_stats,
    }
    print(f"OFFICIAL {split}: {sc['correct']}/{sc['n']} ({sc['accuracy']:.2f}%), case0={c0}/{sc['n']}, tools={sc['mean_tool_calls']:.4f}, pred_wall={pm['wall_s']}s, pred_rss={pm['peak_rss_kib']}KiB, llm={llm_stats}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["ablations", "test", "validation", "all"], required=True)
    args = ap.parse_args()

    metrics_path = ROOT / "outputs" / "resource_metrics.json"
    all_metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}

    if args.task in ("ablations", "all"):
        all_metrics["cpu_ablations_v2"] = run_cpu_ablations()
        metrics_path.write_text(json.dumps(all_metrics, indent=2) + "\n", encoding="utf-8")

    if args.task in ("test", "all"):
        all_metrics["official_test_llm"] = run_split_llm(
            "test", "outputs/test.json", "outputs/test-score.json", "llm_completions_test.jsonl"
        )
        metrics_path.write_text(json.dumps(all_metrics, indent=2) + "\n", encoding="utf-8")

    if args.task in ("validation", "all"):
        all_metrics["official_validation_llm"] = run_split_llm(
            "validation", "outputs/validation.json", "outputs/validation-score.json", "llm_completions_val.jsonl"
        )
        metrics_path.write_text(json.dumps(all_metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
