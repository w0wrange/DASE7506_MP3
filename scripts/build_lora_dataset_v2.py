"""Build strictly train-only Multi-Task LoRA v2 dataset ([SYNTH], [REPAIR], [JUDGE]).

Improvements over v1:
- Uses alias-normalized SQL inside [JUDGE] prompts (style-debiased pairwise judge).
- Includes real train-DB probed_values in [SYNTH] and zero-row/zero-count [REPAIR] prompts.
- Adds hard false-positive candidates (public-passing but failing all-3) + cleaner/semantic mutations.
- Deduplicates pairwise [JUDGE] pairs on normalized SQL so trivial alias variants are skipped.

Never reads validation or test splits, references, or databases.
"""
import hashlib
import json
from pathlib import Path
import random
import sys

from sqlglot import exp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "submission"))

from mp3_sql.common import load_bank, read_jsonl, result_fingerprint
from mp3_sql.environment import Tools
from mp3_sql.sqlite_tool import execute_sql
from prompt_utils import (
    format_judge_prompt,
    format_repair_prompt,
    format_synth_prompt,
    normalize_sql_for_judge,
)
from safety import build_safe_probe_sql
from sql_transforms import (
    SchemaIndex,
    align_projections_with_example,
    audit_join_validity,
    canonical_sql,
    extract_filter_targets,
    generate_structural_repairs,
    missing_question_table_count,
    repair_invalid_joins,
    strip_comments_and_parse,
)


def compute_risk_flags(
    sql: str, question: str, example: dict, ordered: bool, schema_index: SchemaIndex
) -> list[str]:
    tree = strip_comments_and_parse(sql)
    flags = []
    if tree is None:
        return ["parse_error"]
    if audit_join_validity(tree, schema_index) > 0:
        flags.append("invalid_join_edge")
    if missing_question_table_count(sql, question, schema_index) > 0:
        flags.append("missing_question_table")
    q_low = (question or "").casefold()
    if "distinct" in sql.casefold() and "distinct" not in q_low and "unique" not in q_low and "different" not in q_low:
        flags.append("unrequested_distinct")
    if "is not null" in sql.casefold() and "null" not in q_low and "missing" not in q_low:
        flags.append("unrequested_is_not_null")
    if ordered and ("alphabetical" in q_low or "lexicographical" in q_low):
        order_node = tree.args.get("order")
        if order_node is not None:
            for col in order_node.find_all(exp.Column):
                cname = (col.name or "").casefold()
                if cname == "id" or cname.endswith("_id"):
                    flags.append("order_by_id_when_alpha")
                    break
    if int(example.get("row_count") or 0) == 0:
        flags.append("zero_row_public_example")
    elif int(example.get("row_count") or 0) == 1:
        flags.append("single_row_public_example")
    return flags


def grade_all3(sql: str, row: dict, manifest: dict, cases: dict, folder: Path, cache: dict) -> bool:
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


def extract_train_probed_values(
    row: dict, sql: str, schema: list[dict], schema_idx: SchemaIndex, tools: Tools
) -> dict | None:
    targets = extract_filter_targets(sql, schema_idx)
    if not targets:
        return None
    probed: dict[tuple[str, str], list] = {}
    seen: set[tuple[str, str]] = set()
    for tbl, col, _ in targets:
        key = (tbl.casefold(), col.casefold())
        if key in seen:
            continue
        seen.add(key)
        probe_sql = build_safe_probe_sql(tbl, col, schema, limit=50)
        if not probe_sql:
            continue
        res = tools.query(row, probe_sql, check=False)
        if isinstance(res, dict) and res.get("ok"):
            vals = [r[0] for r in (res.get("rows") or []) if r]
            if vals:
                probed[key] = vals[:12]
        if len(probed) >= 2:
            break
    return probed or None


def generate_semantic_mutations(
    gold_sql: str,
    question: str,
    example: dict,
    ordered: bool,
    schema_idx: SchemaIndex,
) -> list[tuple[str, str]]:
    """Combine structural repairs with targeted semantic corruptions of gold_sql."""
    out = list(generate_structural_repairs(gold_sql, question, example, ordered, schema_idx))
    tree = strip_comments_and_parse(gold_sql)
    if not isinstance(tree, exp.Select):
        return out

    # 1. Flip GTE <-> GT or GT <-> EQ
    for node_cls, rep_cls, tag in [
        (exp.GTE, exp.GT, "mut_gte_to_gt"),
        (exp.GT, exp.GTE, "mut_gt_to_gte"),
        (exp.LTE, exp.LT, "mut_lte_to_lt"),
    ]:
        for target in tree.find_all(node_cls):
            mod = tree.copy()
            for cand in mod.find_all(node_cls):
                if cand.sql() == target.sql():
                    cand.replace(rep_cls(this=cand.this, expression=cand.expression))
                    try:
                        out.append((tag, mod.sql(dialect="sqlite")))
                    except Exception:
                        pass
                    break
            break

    # 2. Swap COUNT(DISTINCT col) <-> COUNT(*)
    for cnt in tree.find_all(exp.Count):
        if isinstance(cnt.this, exp.Distinct):
            mod = tree.copy()
            for c2 in mod.find_all(exp.Count):
                if isinstance(c2.this, exp.Distinct):
                    c2.set("this", exp.Star())
                    try:
                        out.append(("mut_count_dist_to_star", mod.sql(dialect="sqlite")))
                    except Exception:
                        pass
                    break
            break

    # 3. Corrupt single column table qualifier in multi-table query (simulate alias typo)
    joins = list(tree.args.get("joins") or [])
    if joins:
        mod = tree.copy()
        tables = list(mod.find_all(exp.Table))
        aliases = [t.alias_or_name for t in tables if t.alias_or_name]
        if len(aliases) >= 2:
            for col in mod.find_all(exp.Column):
                if col.table and col.table.casefold() != aliases[-1].casefold():
                    col.set("table", exp.to_identifier(aliases[-1]))
                    try:
                        out.append(("mut_alias_typo", mod.sql(dialect="sqlite")))
                    except Exception:
                        pass
                    break

    return out


def main():
    folder = ROOT / "mp3_sql" / "data"
    rows, manifest, _ = load_bank("train", folder)
    cases = json.loads((folder / "train_references.json").read_text(encoding="utf-8"))
    gold_map = {
        item["id"]: item["gold_sql"]
        for item in read_jsonl(folder / "train_memory.jsonl")
    }
    assert set(gold_map) == {r["id"] for r in rows}, "Train memory mismatch"

    exec_cache = {}
    tools = Tools(folder, manifest, isolated=False, cache=exec_cache)
    case_cache = {}
    rng = random.Random(75062)

    records = []
    counts = {"SYNTH": 0, "REPAIR": 0, "REPAIR_IDENTITY": 0, "REPAIR_SYNTHETIC": 0, "JUDGE": 0}

    for idx, row in enumerate(rows):
        tid = row["id"]
        question = row["question"]
        schema = tools.schema(row)
        schema_idx = SchemaIndex(schema)
        example = row["example"] or {}
        exp_rows = int(example.get("row_count") or 0)
        ordered = bool(row["ordered"])
        gold_sql = gold_map[tid]
        gold_canon = canonical_sql(gold_sql)

        gold_probed = extract_train_probed_values(row, gold_sql, schema, schema_idx, tools)

        # 1. [SYNTH]: 3 variants per task (few_shot + probed_values + shuffled schemas)
        few_shot = tools.retrieve(row, question)[:2]
        p_synth1 = format_synth_prompt(
            question, schema, example, ordered, few_shot=few_shot, shuffle_seed=None, probed_values=gold_probed
        )
        records.append({"task_id": tid, "mode": "SYNTH", "prompt": p_synth1, "target": gold_sql})
        counts["SYNTH"] += 1

        p_synth2 = format_synth_prompt(
            question, schema, example, ordered, few_shot=None,
            shuffle_seed=1000 + idx, probed_values=gold_probed if idx % 2 == 0 else None,
        )
        records.append({"task_id": tid, "mode": "SYNTH", "prompt": p_synth2, "target": gold_sql})
        counts["SYNTH"] += 1

        p_synth3 = format_synth_prompt(
            question, schema, example, ordered, few_shot=None, shuffle_seed=2000 + idx, probed_values=None
        )
        records.append({"task_id": tid, "mode": "SYNTH", "prompt": p_synth3, "target": gold_sql})
        counts["SYNTH"] += 1

        # 2. Evaluate draft + all unique hints on train public DB & all 3 grading DBs
        draft = row["issue_sql"]
        hints = tools.repair_hint(row)
        pool = [draft] + [h for h in dict.fromkeys(hints) if canonical_sql(h) != canonical_sql(draft)]

        good_cands = []
        bad_cands = []
        fp_cands = []
        seen_canons = set()

        for s_idx, cand_sql in enumerate(pool):
            cc = canonical_sql(cand_sql)
            if cc in seen_canons:
                continue
            seen_canons.add(cc)
            fb = tools.query(row, cand_sql, check=True)
            all3 = grade_all3(cand_sql, row, manifest, cases, folder, case_cache)
            flags = compute_risk_flags(cand_sql, question, example, ordered, schema_idx)
            if all3:
                good_cands.append((cand_sql, fb, flags))
            else:
                bad_cands.append((cand_sql, fb, flags, s_idx))
                if fb.get("matches_example"):
                    fp_cands.append((cand_sql, fb, flags))

        # Surface extra public-passing cleaners to harvest hard false positives
        extra_cleaners = []
        for cand_sql, _, _ in fp_cands[:2]:
            for _, rep in repair_invalid_joins(cand_sql, schema_idx):
                extra_cleaners.append(rep)
            for _, rep in align_projections_with_example(cand_sql, example, schema_idx):
                extra_cleaners.append(rep)
            for _, rep in generate_structural_repairs(cand_sql, question, example, ordered, schema_idx):
                extra_cleaners.append(rep)
        for rep in extra_cleaners[:6]:
            rc = canonical_sql(rep)
            if rc in seen_canons:
                continue
            seen_canons.add(rc)
            fb = tools.query(row, rep, check=True)
            if fb.get("matches_example"):
                all3 = grade_all3(rep, row, manifest, cases, folder, case_cache)
                flags = compute_risk_flags(rep, question, example, ordered, schema_idx)
                if all3:
                    good_cands.append((rep, fb, flags))
                else:
                    fp_cands.append((rep, fb, flags))

        # Identity-preserving repair (prefer hint that passes all3; fallback gold_sql)
        if good_cands:
            id_sql, id_fb, id_flags = good_cands[0]
            p_id = format_repair_prompt(
                question, schema, example, ordered, id_sql, id_fb, id_flags, probed_values=gold_probed
            )
            records.append({"task_id": tid, "mode": "REPAIR_IDENTITY", "prompt": p_id, "target": id_sql})
            counts["REPAIR_IDENTITY"] += 1

        # [REPAIR]: up to 3 false positives + up to 3 bad_cands
        repair_items: list[tuple[str, dict, list[str]]] = []
        used_rep_canon: set[str] = set()
        for csql, fb, flags in fp_cands[:3]:
            cc = canonical_sql(csql)
            if cc not in used_rep_canon:
                used_rep_canon.add(cc)
                repair_items.append((csql, fb, flags))
        for csql, fb, flags, _ in bad_cands:
            if len(repair_items) >= 4:
                break
            cc = canonical_sql(csql)
            if cc not in used_rep_canon:
                used_rep_canon.add(cc)
                repair_items.append((csql, fb, flags))

        for csql, fb, flags in repair_items:
            got_rc = int(fb.get("row_count") or 0) if fb.get("ok") else -1
            is_zero_miss = fb.get("ok") and (
                (got_rc == 0 and exp_rows > 0)
                or (got_rc == 1 and fb.get("rows") == [[0]] and example.get("rows") != [[0]])
            )
            cand_probe = None
            if is_zero_miss:
                cand_probe = extract_train_probed_values(row, csql, schema, schema_idx, tools) or gold_probed
            p_rep = format_repair_prompt(
                question, schema, example, ordered, csql, fb, flags, probed_values=cand_probe
            )
            records.append({"task_id": tid, "mode": "REPAIR", "prompt": p_rep, "target": gold_sql})
            counts["REPAIR"] += 1

        # Synthetic hard mutations of gold_sql -> REPAIR_SYNTHETIC + extra JUDGE negatives
        muts = generate_semantic_mutations(gold_sql, question, example, ordered, schema_idx)
        rng.shuffle(muts)
        synth_fp = []
        added_mut = 0
        for _, mut_sql in muts:
            if added_mut >= 2:
                break
            mc = canonical_sql(mut_sql)
            if mc == gold_canon or mc in used_rep_canon:
                continue
            m_all3 = grade_all3(mut_sql, row, manifest, cases, folder, case_cache)
            if m_all3:
                continue
            used_rep_canon.add(mc)
            m_fb = tools.query(row, mut_sql, check=True)
            m_flags = compute_risk_flags(mut_sql, question, example, ordered, schema_idx)
            p_mrep = format_repair_prompt(question, schema, example, ordered, mut_sql, m_fb, m_flags)
            records.append({"task_id": tid, "mode": "REPAIR_SYNTHETIC", "prompt": p_mrep, "target": gold_sql})
            counts["REPAIR_SYNTHETIC"] += 1
            if m_fb.get("matches_example"):
                synth_fp.append((mut_sql, m_fb, m_flags))
            else:
                bad_cands.append((mut_sql, m_fb, m_flags, 99))
            added_mut += 1

        # 3. [JUDGE]: Order-balanced pairwise verifier with style-normalized SQL
        # Strictly prioritize real public-passing false positives > synthetic false positives > ok wrong queries
        neg_pool: list[str] = []
        for csql, _, _ in fp_cands:
            neg_pool.append(csql)
        for csql, _, _ in synth_fp:
            neg_pool.append(csql)
        for csql, fb, _, _ in bad_cands:
            if fb.get("ok"):
                neg_pool.append(csql)
        if not neg_pool and bad_cands:
            neg_pool.append(bad_cands[0][0])

        hint_good = [c[0] for c in good_cands if canonical_sql(c[0]) != gold_canon]
        good_choices = [gold_sql] + (hint_good[:1] if hint_good else [])

        added_judge = 0
        seen_judge_norm: set[str] = set()
        for j_idx, neg_sql in enumerate(neg_pool):
            if added_judge >= 3:
                break
            good_sql = good_choices[j_idx % len(good_choices)]
            norm_good = normalize_sql_for_judge(good_sql)
            norm_neg = normalize_sql_for_judge(neg_sql)
            if norm_good == norm_neg or norm_neg in seen_judge_norm:
                continue
            seen_judge_norm.add(norm_neg)
            pa = format_judge_prompt(question, schema, example, ordered, good_sql, neg_sql)
            pb = format_judge_prompt(question, schema, example, ordered, neg_sql, good_sql)
            records.append({"task_id": tid, "mode": "JUDGE", "prompt": pa, "target": "A"})
            records.append({"task_id": tid, "mode": "JUDGE", "prompt": pb, "target": "B"})
            counts["JUDGE"] += 2
            added_judge += 1

    rng.shuffle(records)
    out_path = ROOT / "outputs" / "lora_train_data_v2.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    prov = {
        "version": "v2",
        "source_split": "train",
        "num_train_tasks": len(rows),
        "train_bank_sha256": hashlib.sha256((folder / "train.jsonl").read_bytes()).hexdigest(),
        "train_memory_sha256": hashlib.sha256((folder / "train_memory.jsonl").read_bytes()).hexdigest(),
        "total_examples": len(records),
        "counts_by_mode": counts,
        "dataset_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    (ROOT / "outputs" / "lora_data_provenance_v2.json").write_text(
        json.dumps(prov, indent=2) + "\n", encoding="utf-8"
    )
    print("Generated", len(records), "train-only LoRA v2 examples:", counts)


if __name__ == "__main__":
    main()
