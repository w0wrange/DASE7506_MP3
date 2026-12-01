"""Train L2-regularized pairwise ranker strictly on train (480 tasks) via 5-fold schema-grouped CV."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "submission"))

from mp3_sql.common import BUDGET, load_bank, result_fingerprint
from mp3_sql.environment import Episode, Tools
from mp3_sql.sqlite_tool import execute_sql
from ranker import DEFAULT_WEIGHTS, FEATURE_NAMES, CandidateRanker, extract_features
from sql_transforms import SchemaIndex
from submission import SQLRepairAgent


def grade_sql_on_cases(sql: str, row: dict, manifest: dict, cases: dict, folder: Path, cache: dict) -> bool:
    metadata = manifest["databases"][row["db_id"]]
    tables = [t["name"] for t in metadata["schema"]]
    for case in cases["tasks"][row["id"]]:
        path = folder / case["path"]
        cid = (case["database_sha256"], sql)
        res = cache.get(cid)
        if res is None:
            res = execute_sql(path, sql, tables, isolated=False)
            cache[cid] = res
        if not (res["ok"] and result_fingerprint(res, row["ordered"]) == case["expected"]):
            return False
    return True


def collect_train_dataset(checkpoint: Path | None = None):
    folder = ROOT / "mp3_sql" / "data"
    rows, manifest, _ = load_bank("train", folder)
    cases = json.loads((folder / "train_references.json").read_text())
    exec_cache = {}
    tools = Tools(folder, manifest, isolated=False, cache=exec_cache)
    case_cache = {}

    base_ranker = CandidateRanker(checkpoint)
    base_ranker.flags["use_retrieve"] = False
    base_ranker.flags["use_llm"] = False
    dataset = []
    for row in rows:
        agent = SQLRepairAgent(base_ranker)
        ep = Episode(row, tools, BUDGET)
        for _ in range(BUDGET + 1):
            obs = ep.observation()
            act = agent.act(obs)
            ep.step(act)
            if ep.submitted is not None:
                break
        final_obs = ep.observation()
        schema_idx = SchemaIndex(agent.schema) if agent.schema else SchemaIndex(tools.schema(row))
        cands_data = []
        for c in agent.candidates.values():
            feats = extract_features(c, final_obs, schema_idx, agent.retrieval_items)
            all3 = grade_sql_on_cases(c["sql"], row, manifest, cases, folder, case_cache)
            cands_data.append({
                "sql": c["sql"],
                "source": c["source"],
                "matches_example": 1 if c.get("feedback", {}).get("matches_example") else 0,
                "ok": 1 if c.get("feedback", {}).get("ok") else 0,
                "all3": 1 if all3 else 0,
                "feats": feats,
            })
        dataset.append({
            "id": row["id"],
            "db_id": row["db_id"],
            "question": row["question"],
            "submitted": ep.submitted,
            "cands": cands_data,
        })
    return dataset


def fit_pairwise_logistic(
    train_items: list[dict], l2: float, prior_scale: float = 0.0, steps: int = 350, lr: float = 0.12
) -> list[float]:
    """Fit convex within-tier pairwise logistic loss with L2 regularization toward prior."""
    d = len(FEATURE_NAMES)
    prior = [prior_scale * DEFAULT_WEIGHTS[k] for k in FEATURE_NAMES]
    w = list(prior)
    pairs = []
    for item in train_items:
        cands = item["cands"]
        for pos in cands:
            if not pos["all3"]:
                continue
            for neg in cands:
                if neg["all3"] or pos["matches_example"] != neg["matches_example"]:
                    continue
                weight = 2.0 if pos["matches_example"] == 1 else 1.0
                diff = [a - b for a, b in zip(pos["feats"], neg["feats"])]
                pairs.append((weight, diff))

    if not pairs:
        return [DEFAULT_WEIGHTS[k] for k in FEATURE_NAMES]

    total_w = sum(p[0] for p in pairs)
    m = [0.0] * d
    v = [0.0] * d
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        grad = [l2 * (wi - pi) for wi, pi in zip(w, prior)]
        for pw, diff in pairs:
            dot = sum(wi * di for wi, di in zip(w, diff))
            if dot > 30.0:
                sig = 0.0
            elif dot < -30.0:
                sig = 1.0
            else:
                sig = 1.0 / (1.0 + math.exp(dot))
            scale = -(pw / total_w) * sig
            for j in range(d):
                grad[j] += scale * diff[j]
        for j in range(d):
            m[j] = b1 * m[j] + (1.0 - b1) * grad[j]
            v[j] = b2 * v[j] + (1.0 - b2) * (grad[j] ** 2)
            m_hat = m[j] / (1.0 - b1 ** t)
            v_hat = v[j] / (1.0 - b2 ** t)
            w[j] -= lr * m_hat / (math.sqrt(v_hat) + eps)
    return w


def eval_weights(items: list[dict], w: list[float]) -> tuple[int, int]:
    correct = 0
    for item in items:
        cands = item["cands"]
        best = max(
            cands,
            key=lambda c: (
                c["matches_example"],
                sum(wi * fi for wi, fi in zip(w, c["feats"])),
                c["ok"],
            ),
        )
        correct += best["all3"]
    return correct, len(items)


def make_schema_folds(dataset: list[dict], k: int = 5) -> list[list[dict]]:
    by_db = defaultdict(list)
    for item in dataset:
        by_db[item["db_id"]].append(item)
    dbs = sorted(by_db.keys(), key=lambda db: (-len(by_db[db]), db))
    folds = [[] for _ in range(k)]
    for db in dbs:
        smallest = min(range(k), key=lambda idx: len(folds[idx]))
        folds[smallest].extend(by_db[db])
    return folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "submission" / "config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "submission" / "config.json")
    parser.add_argument("--dataset-output", type=Path)
    args = parser.parse_args()
    print("Collecting train candidate pool (480 tasks)...")
    dataset = collect_train_dataset(args.checkpoint)
    if args.dataset_output:
        args.dataset_output.write_text(json.dumps(dataset, ensure_ascii=False), encoding="utf-8")
    oracle_all3 = sum(1 for item in dataset if any(c["all3"] for c in item["cands"]))
    oracle_pub = sum(1 for item in dataset if any(c["matches_example"] for c in item["cands"]))
    default_w = [DEFAULT_WEIGHTS[k] for k in FEATURE_NAMES]
    def_corr, total = eval_weights(dataset, default_w)
    print(f"Train pool: n={total}, pub_oracle={oracle_pub}/{total} ({100*oracle_pub/total:.2f}%), "
          f"all3_oracle={oracle_all3}/{total} ({100*oracle_all3/total:.2f}%), "
          f"default_weights={def_corr}/{total} ({100*def_corr/total:.2f}%)")

    folds = make_schema_folds(dataset, k=5)
    best_cfg = None
    best_cv = -1
    cv_records = []
    for prior_scale in (0.0, 0.25):
        for l2 in (0.003, 0.01, 0.03, 0.1, 0.3):
            oof_correct = 0
            for f_idx in range(5):
                val_fold = folds[f_idx]
                tr_folds = [x for i, f in enumerate(folds) if i != f_idx for x in f]
                w = fit_pairwise_logistic(tr_folds, l2=l2, prior_scale=prior_scale)
                c, _ = eval_weights(val_fold, w)
                oof_correct += c
            acc = 100.0 * oof_correct / total
            cv_records.append({"prior_scale": prior_scale, "l2": l2, "oof_correct": oof_correct, "oof_acc": acc})
            print(f"  prior={prior_scale:.2f}, L2={l2:.4f} -> 5-fold schema-CV OOF = {oof_correct}/{total} ({acc:.2f}%)")
            if oof_correct > best_cv:
                best_cv = oof_correct
                best_cfg = (prior_scale, l2)

    best_prior, best_l2 = best_cfg
    final_w = fit_pairwise_logistic(dataset, l2=best_l2, prior_scale=best_prior)
    fit_corr, _ = eval_weights(dataset, final_w)
    print(f"\nSelected prior={best_prior}, L2={best_l2} (5-fold CV={best_cv}/{total} = {100*best_cv/total:.2f}%, "
          f"full train fit={fit_corr}/{total} = {100*fit_corr/total:.2f}%)")

    weights_dict = {name: round(val, 6) for name, val in zip(FEATURE_NAMES, final_w)}
    print("\nTop learned weights:")
    for name, val in sorted(weights_dict.items(), key=lambda kv: abs(kv[1]), reverse=True)[:15]:
        print(f"  {name:30s}: {val:+.4f}")

    config = {
        "method": "perceive-plan-act-sql-repair-v1",
        "trained_on": "train (480 tasks, 118 schemas)",
        "cv_protocol": "5-fold schema-grouped CV",
        "selected_l2": best_l2,
        "cv_results": cv_records,
        "train_oracle_all3": oracle_all3,
        "train_oof_correct": best_cv,
        "flags": {
            "use_cleaners": True,
            "use_repair_loop": True,
            "use_probe": True,
            "use_retrieve": False,
            "use_learned_weights": True,
            "use_llm": True,
        },
        "weights": weights_dict,
    }
    cfg_path = args.output
    cfg_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {cfg_path} ({cfg_path.stat().st_size} bytes)")

    # Print remaining error summary on train for diagnostics
    misses = []
    false_pos = []
    for item in dataset:
        cands = item["cands"]
        best = max(
            cands,
            key=lambda c: (
                c["matches_example"],
                sum(wi * fi for wi, fi in zip(final_w, c["feats"])),
                c["ok"],
            ),
        )
        if not best["all3"]:
            if best["matches_example"]:
                false_pos.append((item, best))
            else:
                misses.append((item, best))
    print(f"\nRemaining train errors: {len(false_pos)} false positives (oracle exists in "
          f"{sum(1 for it, _ in false_pos if any(c['all3'] for c in it['cands']))}), "
          f"{len(misses)} public misses")


if __name__ == "__main__":
    main()
