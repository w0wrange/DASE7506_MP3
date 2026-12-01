"""Pure-Python feature extraction and learned candidate ranking for SQL repair."""
import json
import math
from pathlib import Path
import re
from sqlglot import exp

from safety import strip_comments_and_parse
from sql_transforms import (
    SchemaIndex,
    _expr_label,
    _infer_col_type_from_example,
    _infer_expr_type,
    _norm_ident,
    _unused_join_indices,
    audit_join_validity,
    missing_question_table_count,
    expected_aggregate,
    projection_agreement,
    question_cues,
    resolve_alias_map,
)

FEATURE_NAMES = [
    "matches_example",
    "pub_ok",
    "col_count_match",
    "col_exact_match_ratio",
    "col_type_match_ratio",
    "row_count_match",
    "row_count_diff_log",
    "cell_overlap_ratio",
    "is_from_hint",
    "is_original_draft",
    "is_repaired",
    "hint_vote_frac",
    "unrequested_distinct",
    "requested_distinct_match",
    "unrequested_count_distinct",
    "unrequested_is_not_null",
    "unused_join_count",
    "avg_sum_over_join_risk",
    "join_count_norm",
    "subquery_no_agg_risk",
    "has_group_by",
    "has_order_by",
    "ordered_clause_match",
    "low_row_check",
    "low_row_x_unreq_distinct",
    "low_row_x_unused_join",
    "low_row_x_is_draft",
    "low_row_x_avg_join_risk",
    "retrieve_struct_agreement",
    "invalid_join_edge_count",
    "missing_question_table_count",
    "zero_row_x_invalid_join",
    "zero_row_x_missing_q_table",
    "aggregate_contract",
    "projection_contract",
    "unrequested_text_predicates",
    "aggregate_unused_join_count",
    "per_group_without_grouping",
    "count_superlative_without_count_order",
    "alphabetical_id_order",
    "same_public_row_order",
    "missing_requested_count_distinct",
]

DEFAULT_WEIGHTS = {
    "matches_example": 10.0,
    "pub_ok": 2.5,
    "col_count_match": 1.4,
    "col_exact_match_ratio": 1.8,
    "col_type_match_ratio": 0.8,
    "row_count_match": 1.2,
    "row_count_diff_log": -0.6,
    "cell_overlap_ratio": 1.5,
    "is_from_hint": 1.0,
    "is_original_draft": -0.6,
    "is_repaired": 0.4,
    "hint_vote_frac": 1.2,
    "unrequested_distinct": -1.1,
    "requested_distinct_match": 0.6,
    "unrequested_count_distinct": -1.2,
    "unrequested_is_not_null": -0.8,
    "unused_join_count": -1.4,
    "avg_sum_over_join_risk": -1.5,
    "join_count_norm": -0.25,
    "subquery_no_agg_risk": -1.0,
    "has_group_by": 0.1,
    "has_order_by": 0.1,
    "ordered_clause_match": 0.5,
    "low_row_check": -0.1,
    "low_row_x_unreq_distinct": -0.8,
    "low_row_x_unused_join": -0.9,
    "low_row_x_is_draft": -0.7,
    "low_row_x_avg_join_risk": -0.8,
    "retrieve_struct_agreement": 0.35,
    "invalid_join_edge_count": -2.5,
    "missing_question_table_count": -1.2,
    "zero_row_x_invalid_join": -2.0,
    "zero_row_x_missing_q_table": -1.5,
    "aggregate_contract": 0.75,
    "projection_contract": 0.0,
    "unrequested_text_predicates": 0.0,
    "aggregate_unused_join_count": 0.0,
    "per_group_without_grouping": 0.0,
    "count_superlative_without_count_order": 0.0,
    "alphabetical_id_order": 0.0,
    "same_public_row_order": 0.0,
    "missing_requested_count_distinct": -0.65,
}


def _sql_signature(sql: str) -> dict:
    tree = strip_comments_and_parse(sql)
    if tree is None:
        return {"distinct": False, "joins": 0, "group": False, "set_op": False}
    return {
        "distinct": isinstance(tree, exp.Select) and tree.args.get("distinct") is not None,
        "joins": len(list(tree.find_all(exp.Join))),
        "group": bool(list(tree.find_all(exp.Group))),
        "set_op": isinstance(tree, exp.SetOperation),
    }


def _question_alignment(
    tree: exp.Expression | None, question: str, schema_index: SchemaIndex | None,
) -> tuple[float, float, float, float, float]:
    if not isinstance(tree, exp.Select):
        return (0.0,) * 5
    words = " " + " ".join(re.findall(r"\w+", question.casefold())) + " "
    unrequested = 0.0
    for condition in tree.find_all(exp.EQ, exp.NEQ, exp.Like):
        if not isinstance(condition.this, exp.Column) or not isinstance(condition.expression, exp.Literal):
            continue
        literal = condition.expression
        if not literal.is_string:
            continue
        tokens = re.findall(r"\w+", literal.this.casefold())
        if tokens and len("".join(tokens)) >= 3 and (" " + " ".join(tokens) + " ") not in words:
            unrequested += 1.0
    aggregates = any(isinstance(expr.unalias(), exp.AggFunc) for expr in tree.expressions)
    redundant_joins = len(_unused_join_indices(tree, schema_index, allow_aggregate=True)) if aggregates else 0
    group_missing = aggregates and not tree.args.get("group") and bool(re.search(r"\b(?:for each|for every|per)\b", words))
    order = tree.args.get("order")
    ranks_by_count = order and order.find(exp.Count)
    lacks_count_order = bool(re.search(
        r"\b(?:most common|least common|(?:largest|greatest|highest|smallest|lowest|least) number of)\b",
        words,
    )) and not ranks_by_count
    alphabetic = bool(re.search(r"\balphabetic(?:al(?:ly)?)?\b", words))
    sorts_by_id = order is not None and any(
        bool(re.search(r"(?:^|_)id$", col.name.casefold())) for col in order.find_all(exp.Column)
    )
    return unrequested, float(redundant_joins), float(group_missing), float(lacks_count_order), float(alphabetic and sorts_by_id)


def extract_features(
    cand: dict,
    observation: dict,
    schema_index: SchemaIndex | None,
    retrieval_items: list[dict] | None = None,
) -> list[float]:
    """Compute fixed-order feature vector for a candidate SQL dictionary.

    cand keys expected:
      sql, source ('draft'|'hint'|'repair'), hint_vote_frac (float),
      checked (bool), feedback (dict|None)
    """
    sql = cand["sql"]
    fb = cand.get("feedback") or {}
    example = observation.get("example") or {}
    exp_cols = example.get("columns") or []
    exp_rows = example.get("rows") or []
    exp_row_count = int(example.get("row_count") or 0)
    ordered = bool(observation.get("ordered", False))
    question = observation.get("task", {}).get("question", "")
    cues = question_cues(question)

    matches_example = 1.0 if fb.get("matches_example") else 0.0
    pub_ok = 1.0 if fb.get("ok") else 0.0

    tree = strip_comments_and_parse(sql)
    exprs = list(tree.expressions or []) if isinstance(tree, exp.Select) else []
    alias_map = resolve_alias_map(tree) if isinstance(tree, exp.Select) else {}

    k = len(exp_cols)
    got_cols = fb.get("columns") or []
    n_proj = len(got_cols) if fb.get("ok") else len(exprs)
    col_count_match = 1.0 if (k > 0 and n_proj == k) else 0.0

    # Column name and type alignment vs example
    col_exact_ratio = 0.0
    col_type_ratio = 0.0
    if k > 0 and exprs and len(exprs) == k:
        exact_hits = 0.0
        type_hits = 0.0
        for i in range(k):
            lbl = _expr_label(exprs[i])
            if lbl.casefold() == exp_cols[i].casefold():
                exact_hits += 1.0
            elif _norm_ident(lbl) == _norm_ident(exp_cols[i]):
                exact_hits += 0.85
            ex_t = _infer_col_type_from_example(exp_rows, i)
            ex_e = _infer_expr_type(exprs[i], alias_map, schema_index)
            if ex_t != "unknown" and ex_e != "unknown":
                type_hits += 1.0 if ex_t == ex_e else -0.5
        col_exact_ratio = exact_hits / k
        col_type_ratio = type_hits / k

    # Row count & cell overlap
    got_row_count = int(fb.get("row_count") or 0) if fb.get("ok") else 0
    row_count_match = 1.0 if (fb.get("ok") and got_row_count == exp_row_count) else 0.0
    row_diff = abs(got_row_count - exp_row_count) if fb.get("ok") else (exp_row_count + 5)
    row_diff_log = math.log1p(row_diff)

    cell_overlap = 0.0
    if fb.get("ok") and exp_rows and fb.get("rows"):
        exp_cells = {str(c).strip().casefold() for r in exp_rows[:8] for c in r if c is not None}
        got_cells = {str(c).strip().casefold() for r in fb["rows"][:8] for c in r if c is not None}
        if exp_cells:
            cell_overlap = len(exp_cells & got_cells) / len(exp_cells)

    src = cand.get("source", "repair")
    is_hint = 1.0 if src == "hint" else 0.0
    is_draft = 1.0 if src == "draft" else 0.0
    is_repaired = 1.0 if src == "repair" else 0.0
    hint_vote_frac = float(cand.get("hint_vote_frac") or 0.0)

    has_distinct = isinstance(tree, exp.Select) and tree.args.get("distinct") is not None
    unreq_distinct = 1.0 if (has_distinct and not cues["wants_distinct"]) else 0.0
    req_distinct_match = 1.0 if (has_distinct and cues["wants_distinct"]) else 0.0

    has_cd = False
    has_count = False
    has_is_not_null = False
    joins = []
    unused_joins = 0.0
    avg_sum_join_risk = 0.0
    subq_no_agg_risk = 0.0
    has_group = 0.0
    has_order = 0.0

    if isinstance(tree, exp.Select):
        counts = list(tree.find_all(exp.Count))
        has_count = bool(counts)
        has_cd = any(isinstance(c.this, exp.Distinct) for c in counts)
        w = tree.args.get("where")
        if w is not None:
            has_is_not_null = any(
                isinstance(n, exp.Not) and isinstance(n.this, exp.Is) and isinstance(n.this.expression, exp.Null)
                for n in w.find_all(exp.Not)
            )
            for cmp_n in w.find_all(exp.GT, exp.GTE, exp.LT, exp.LTE):
                rhs = cmp_n.expression
                if isinstance(rhs, exp.Subquery) and isinstance(rhs.this, exp.Select):
                    p = rhs.this.expressions
                    if p and len(p) == 1:
                        inner_p = p[0].this if isinstance(p[0], exp.Alias) else p[0]
                        if isinstance(inner_p, exp.Column):
                            subq_no_agg_risk = 1.0
        joins = list(tree.args.get("joins") or [])
        unused_joins = float(len(_unused_join_indices(tree, schema_index)))
        has_avg_sum = any(isinstance(n, (exp.Avg, exp.Sum)) for n in exprs)
        if has_avg_sum and len(joins) >= 1 and not tree.args.get("group"):
            j0 = joins[0]
            if isinstance(j0.this, exp.Table):
                j_keys = {j0.this.name.casefold(), (j0.this.alias or j0.this.name).casefold()}
                sel_refs = {c.table.casefold() for e in exprs for c in e.find_all(exp.Column) if c.table}
                if not (j_keys & sel_refs):
                    avg_sum_join_risk = 1.0
        has_group = 1.0 if tree.args.get("group") is not None else 0.0
        has_order = 1.0 if tree.args.get("order") is not None else 0.0

    unreq_cd = 1.0 if (has_cd and not cues["wants_distinct"]) else 0.0
    if k == 1 and exp_cols and "count(*)" in exp_cols[0].casefold() and has_cd:
        unreq_cd = 1.0
    unreq_nn = 1.0 if (has_is_not_null and not cues["wants_not_null"]) else 0.0

    ordered_clause_match = 1.0 if (ordered and has_order > 0.5) or (not ordered and has_order < 0.5) else 0.0
    low_row_check = 1.0 if (matches_example > 0.5 and exp_row_count <= 1) else 0.0
    zero_row_check = 1.0 if (matches_example > 0.5 and exp_row_count == 0) else 0.0
    invalid_join_cnt = float(audit_join_validity(tree, schema_index))
    missing_q_tbl_cnt = float(missing_question_table_count(sql, observation.get("task", {}).get("question", ""), schema_index))
    aggregate_matches = [
        projection_agreement(expr, label)
        for expr, label in zip(exprs, exp_cols)
        if expected_aggregate(label)
    ] if len(exprs) == len(exp_cols) else []
    aggregate_contract = sum(aggregate_matches) / max(1, len(aggregate_matches))
    projection_contract = (
        sum(projection_agreement(expr, label) for expr, label in zip(exprs, exp_cols)) / k
        if k and len(exprs) == k else 0.0
    )
    question_alignment = _question_alignment(tree, question, schema_index)
    same_public_row_order = float(
        exp_row_count > 1 and bool(fb.get("ok")) and exp_rows == fb.get("rows")
    )

    ret_agree = 0.0
    if retrieval_items:
        sig = _sql_signature(sql)
        sims = []
        for item in retrieval_items:
            gs = _sql_signature(item.get("gold_sql", ""))
            s = 0.0
            s += 0.4 if sig["distinct"] == gs["distinct"] else -0.2
            s += 0.3 if (sig["joins"] > 0) == (gs["joins"] > 0) else -0.1
            s += 0.3 if sig["group"] == gs["group"] else -0.1
            sims.append(s)
        ret_agree = sum(sims) / len(sims)

    return [
        matches_example,
        pub_ok,
        col_count_match,
        col_exact_ratio,
        col_type_ratio,
        row_count_match,
        row_diff_log,
        cell_overlap,
        is_hint,
        is_draft,
        is_repaired,
        hint_vote_frac,
        unreq_distinct,
        req_distinct_match,
        unreq_cd,
        unreq_nn,
        unused_joins,
        avg_sum_join_risk,
        min(len(joins), 4) / 4.0,
        subq_no_agg_risk,
        has_group,
        has_order,
        ordered_clause_match,
        low_row_check,
        low_row_check * unreq_distinct,
        low_row_check * unused_joins,
        low_row_check * is_draft,
        low_row_check * avg_sum_join_risk,
        ret_agree,
        invalid_join_cnt,
        missing_q_tbl_cnt,
        zero_row_check * invalid_join_cnt,
        zero_row_check * missing_q_tbl_cnt,
        aggregate_contract,
        projection_contract,
        *question_alignment,
        same_public_row_order,
        float(cues["wants_distinct"] and has_count and not has_cd),
    ]


class CandidateRanker:
    """Linear candidate scorer with checkpointed weights and behavior flags."""

    def __init__(self, checkpoint: str | Path | None = None):
        self.weights = dict(DEFAULT_WEIGHTS)
        self.flags = {
            "use_cleaners": True,
            "use_repair_loop": True,
            "use_probe": True,
            "use_retrieve": False,
            "use_learned_weights": True,
            "use_llm": True,
            "use_llm_fewshot": True,
        }
        if checkpoint is not None:
            data = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
            if "flags" in data and isinstance(data["flags"], dict):
                self.flags.update(data["flags"])
            if self.flags.get("use_learned_weights", True) and isinstance(data.get("weights"), dict):
                for k, v in data["weights"].items():
                    if k in self.weights:
                        self.weights[k] = float(v)

    def score(
        self,
        cand: dict,
        observation: dict,
        schema_index: SchemaIndex | None,
        retrieval_items: list[dict] | None = None,
    ) -> float:
        feats = extract_features(cand, observation, schema_index, retrieval_items)
        return sum(self.weights.get(name, 0.0) * val for name, val in zip(FEATURE_NAMES, feats))

    def select_best(
        self,
        candidates: list[dict],
        observation: dict,
        schema_index: SchemaIndex | None,
        retrieval_items: list[dict] | None = None,
        score_bonus: dict[str, float] | None = None,
    ) -> str:
        if not candidates:
            return observation["issue_sql"]
        bonus = score_bonus or {}
        scored = [
            (
                self.score(c, observation, schema_index, retrieval_items) + bonus.get(c.get("canon", ""), 0.0),
                1 if c.get("feedback", {}).get("matches_example") else 0,
                1 if c.get("feedback", {}).get("ok") else 0,
                c["sql"],
            )
            for c in candidates
        ]
        scored.sort(key=lambda x: (x[1], x[0], x[2]), reverse=True)
        return scored[0][3]
