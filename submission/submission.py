"""Stateful Perceive-Plan-Act SQL Repair Agent for DASE7506 MP3."""
from collections import Counter
import math
from pathlib import Path
import sys

from sqlglot import exp

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from llm_engine import TaskLLMBudget, is_llm_configured
from ranker import CandidateRanker
from safety import (
    action_identity,
    build_safe_probe_sql,
    can_take_action,
    is_valid_readonly_sql,
    sanitize_retrieve_query,
    strip_comments_and_parse,
)
from sql_transforms import (
    SchemaIndex,
    align_projections_with_example,
    apply_probe_values,
    audit_join_validity,
    bound_query_key,
    canonical_sql,
    extract_filter_targets,
    generate_structural_repairs,
    missing_question_table_count,
    projection_from_feedback,
    repair_invalid_joins,
    repair_schema_errors,
    repair_sqlite_compat,
    repair_top_k_limit,
    semantic_repairs,
)

_RANKER_CACHE: dict[str, CandidateRanker] = {}
_CHECKED_REPAIR_PREFERENCES = {
    "direct_entity_lookup": 0.7,
    "exact_cardinality": 0.65,
    "exact_quoted_filters": 0.6,
    "alphabetical_sort_key": 0.75,
    "ground_aggregate_columns": 0.45,
    "grouped_relation_count": 0.8,
}


def _get_ranker(checkpoint: str | Path | None) -> CandidateRanker:
    key = str(Path(checkpoint).resolve()) if checkpoint is not None else "__default__"
    if key not in _RANKER_CACHE:
        _RANKER_CACHE[key] = CandidateRanker(checkpoint)
    return _RANKER_CACHE[key]


class SQLRepairAgent:
    """Bounded perceive-plan-act SQL repair controller."""

    def __init__(self, ranker: CandidateRanker):
        self.ranker = ranker
        self.used_identities: set[str] = set()
        self.schema: list[dict] | None = None
        self.schema_index: SchemaIndex | None = None
        self.hints: list[str] | None = None
        self.hint_votes: dict[str, float] = {}
        self.retrieval_items: list[dict] | None = None
        self.candidates: dict[str, dict] = {}
        self.checked_raw: set[str] = set()
        self.bound_keys: dict[str, str | None] = {}
        self.probed_cols: dict[tuple[str, str], list] = {}
        self.pending_probe_target: tuple[str, str, str] | None = None
        self.repair_queue: list[tuple[int, str, str, str]] = []
        self.enqueued_canon: set[str] = set()
        self.semantic_preferences: dict[str, float] = {}
        self.llm: TaskLLMBudget | None = None
        self.llm_steps_done: list[str] = []
        self.observed_events = 0

    def _register_candidate(self, sql: str, source: str, feedback: dict | None = None) -> str:
        c = canonical_sql(sql)
        frac = self.hint_votes.get(c, 0.0)
        if c not in self.candidates:
            self.candidates[c] = {
                "sql": sql,
                "canon": c,
                "source": source,
                "hint_vote_frac": frac,
                "feedback": feedback or {},
            }
        else:
            entry = self.candidates[c]
            if feedback:
                entry["feedback"] = feedback
                entry["sql"] = sql
            if source == "hint" and entry["source"] != "draft":
                entry["source"] = "hint"
            entry["hint_vote_frac"] = max(entry["hint_vote_frac"], frac)
        return c

    def _perceive_history(self, observation: dict) -> None:
        history = observation.get("history", [])
        issue_sql = observation.get("issue_sql", "")
        if canonical_sql(issue_sql) not in self.candidates:
            self._register_candidate(issue_sql, "draft")

        new_events = history[self.observed_events:]
        self.observed_events = len(history)
        for ev in new_events:
            tool = ev.get("tool")
            obs = ev.get("observation")
            if tool == "schema" and isinstance(obs, list):
                if self.schema is None:
                    self.schema = obs
                    self.schema_index = SchemaIndex(obs)
            elif tool == "repair_hint" and isinstance(obs, list):
                if self.hints is None:
                    self.hints = [h for h in obs if isinstance(h, str) and h.strip()]
                    counts = Counter(canonical_sql(h) for h in self.hints)
                    total = max(1, len(self.hints))
                    self.hint_votes = {k: v / total for k, v in counts.items()}
                    for h in self.hints:
                        self._register_candidate(h, "hint")
            elif tool == "retrieve" and isinstance(obs, list):
                self.retrieval_items = obs
            elif tool == "check":
                sql = ev.get("sql", "")
                self.checked_raw.add(sql)
                src = "draft" if sql == issue_sql else ("hint" if self.hints and sql in self.hints else "repair")
                self._register_candidate(sql, src, obs if isinstance(obs, dict) else {})
            elif tool == "execute" and self.pending_probe_target is not None:
                tbl, col, base_sql = self.pending_probe_target
                self.pending_probe_target = None
                if isinstance(obs, dict) and obs.get("ok"):
                    vals = [r[0] for r in (obs.get("rows") or []) if r]
                    self.probed_cols[(tbl.casefold(), col.casefold())] = vals
                    question = observation.get("task", {}).get("question", "")
                    for tag, rep_sql in apply_probe_values(
                        base_sql, tbl, col, vals, question, self.schema_index
                    ):
                        self._enqueue(95, rep_sql, tag, "repair")

    def _enqueue(self, priority: int, sql: str, tag: str, source: str = "repair") -> None:
        if not sql:
            return
        allowed = self.schema_index.table_names if self.schema_index else None
        if not is_valid_readonly_sql(sql, allowed):
            return
        c = canonical_sql(sql)
        preference = _CHECKED_REPAIR_PREFERENCES.get(tag)
        if preference is not None:
            self.semantic_preferences[c] = max(preference, self.semantic_preferences.get(c, 0.0))
        if tag in ("rebuild_inner_joins", "repair_invalid_fk_join"):
            equivalent = self._equivalent_checked_query(sql)
            if equivalent is not None and equivalent["source"] == "draft":
                key = equivalent["canon"]
                self.semantic_preferences[key] = max(0.8, self.semantic_preferences.get(key, 0.0))
        if c in self.enqueued_canon:
            return
        if c in self.candidates and self.candidates[c].get("feedback"):
            return
        self.enqueued_canon.add(c)
        self.repair_queue.append((priority, sql, tag, source))

    def _emit_action(self, action: dict, observation: dict) -> dict | None:
        if action["tool"] == "check" and self._already_checked(action["sql"]):
            return None
        if can_take_action(action, observation, self.used_identities):
            if action["tool"] != "submit":
                self.used_identities.add(action_identity(action))
            return action
        return None

    def _already_checked(self, sql: str) -> bool:
        if sql in self.checked_raw:
            return True
        return self._equivalent_checked_query(sql) is not None

    def _equivalent_checked_query(self, sql: str) -> dict | None:
        if not self.schema_index or not self.ranker.flags.get("deduplicate_bound_queries", True):
            return None
        if sql not in self.bound_keys:
            self.bound_keys[sql] = bound_query_key(sql, self.schema_index)
        key = self.bound_keys[sql]
        if key is None:
            return None
        for checked in sorted(self.checked_raw):
            if checked not in self.bound_keys:
                self.bound_keys[checked] = bound_query_key(checked, self.schema_index)
            if self.bound_keys[checked] == key:
                return self.candidates.get(canonical_sql(checked))
        return None

    def _risk_flags(self, sql: str, observation: dict) -> list[str]:
        question = observation.get("task", {}).get("question", "")
        example = observation.get("example") or {}
        tree = strip_comments_and_parse(sql)
        flags = []
        if tree is None:
            return ["parse_error"]
        if self.schema_index and audit_join_validity(tree, self.schema_index) > 0:
            flags.append("invalid_join_edge")
        if self.schema_index and missing_question_table_count(sql, question, self.schema_index) > 0:
            flags.append("missing_question_table")
        q_low = question.casefold()
        if "distinct" in sql.casefold() and not any(w in q_low for w in ("distinct", "unique", "different")):
            flags.append("unrequested_distinct")
        if "is not null" in sql.casefold() and not any(w in q_low for w in ("null", "missing")):
            flags.append("unrequested_is_not_null")
        if bool(observation.get("ordered", False)) and ("alphabetical" in q_low or "lexicographical" in q_low):
            order_node = tree.args.get("order")
            if order_node is not None:
                for col in order_node.find_all(exp.Column):
                    cname = (col.name or "").casefold()
                    if cname == "id" or cname.endswith("_id"):
                        flags.append("order_by_id_when_alpha")
                        break
        rc = int(example.get("row_count") or 0)
        if rc == 0:
            flags.append("zero_row_public_example")
        elif rc == 1:
            flags.append("single_row_public_example")
        return flags

    def _submit_best(self, observation: dict) -> dict:
        allowed = self.schema_index.table_names if self.schema_index else None
        valid_cands = [
            c for c in self.candidates.values()
            if is_valid_readonly_sql(c["sql"], allowed)
        ]
        if not valid_cands:
            valid_cands = list(self.candidates.values())

        bonus: dict[str, float] = {}
        passing = [c for c in valid_cands if c.get("feedback", {}).get("matches_example")]
        if self.ranker.flags.get("prefer_grounded_repairs", True):
            bonus = {
                c["canon"]: self.semantic_preferences[c["canon"]]
                for c in passing if c["canon"] in self.semantic_preferences
            }
        ex = observation.get("example") or {}
        exp_row_count = int(ex.get("row_count") or 0)
        if not passing:
            for candidate in sorted(
                valid_cands,
                key=lambda c: self.ranker.score(c, observation, self.schema_index, self.retrieval_items),
                reverse=True,
            ):
                projected = projection_from_feedback(
                    candidate["sql"], ex, candidate.get("feedback") or {},
                    bool(observation.get("ordered", False)), self.schema_index,
                )
                if projected:
                    return {"tool": "submit", "sql": projected}
        if (self.llm is not None and self.llm.remaining() >= 2 and len(passing) >= 2
                and self.ranker.flags.get("use_llm_judge", True)):
            ranked_passing = sorted(
                passing,
                key=lambda c: self.ranker.score(c, observation, self.schema_index, self.retrieval_items),
                reverse=True,
            )
            top_c = ranked_passing[0]
            llm_passing = [c for c in ranked_passing[1:] if c.get("from_llm")]
            alt_c = llm_passing[0] if llm_passing else ranked_passing[1]
            top_flags = self._risk_flags(top_c["sql"], observation)
            alt_flags = self._risk_flags(alt_c["sql"], observation)
            top_risk = any(f in top_flags for f in ("invalid_join_edge", "missing_question_table"))
            alt_risk = any(f in alt_flags for f in ("invalid_join_edge", "missing_question_table"))
            if top_c["canon"] != alt_c["canon"]:
                q = observation.get("task", {}).get("question", "")
                ord_flag = bool(observation.get("ordered", False))
                margin, agreed = self.llm.judge_pair(q, self.schema, ex, ord_flag, top_c["sql"], alt_c["sql"])
                if agreed:
                    if margin < 0 and alt_risk and not top_risk:
                        pass
                    else:
                        judge_w = 1.8 if exp_row_count <= 1 else 1.2
                        bonus[top_c["canon"]] = bonus.get(top_c["canon"], 0) + judge_w * math.tanh(margin / 2.0)

        best_sql = self.ranker.select_best(
            valid_cands, observation, self.schema_index, self.retrieval_items, score_bonus=bonus
        )
        return {"tool": "submit", "sql": best_sql}

    def _populate_cleaner_candidates(self, observation: dict) -> None:
        """Generate generalization cleaners for passing candidates."""
        if not self.ranker.flags.get("use_cleaners", True):
            return
        question = observation.get("task", {}).get("question", "")
        example = observation.get("example") or {}
        ordered = bool(observation.get("ordered", False))
        passing = [
            c for c in self.candidates.values()
            if c.get("feedback", {}).get("matches_example")
        ]
        priority_map = {
            "align_projection_order": 96,
            "count_distinct_to_star": 92,
            "remove_is_not_null": 88,
            "avg_join_to_semijoin": 86,
            "decorrelate_subquery_agg": 84,
            "prune_unused_joins": 82,
            "join_to_in_subquery": 76,
            "remove_distinct": 78,
        }
        for cand in passing:
            sql = cand["sql"]
            self._enqueue_semantic_repairs(sql, observation)
            for tag, rep in repair_invalid_joins(sql, self.schema_index):
                self._enqueue(97, rep, tag, "repair")
            for tag, rep in align_projections_with_example(sql, example, self.schema_index):
                if tag == "align_projection_order":
                    self._enqueue(priority_map[tag], rep, tag, "repair")
            for tag, rep in generate_structural_repairs(
                sql, question, example, ordered, self.schema_index, cand.get("feedback")
            ):
                if tag in priority_map:
                    # Skip remove_distinct if question explicitly wants distinct
                    if tag in ("remove_distinct", "count_distinct_to_star") and "distinct" in question.casefold():
                        continue
                    self._enqueue(priority_map[tag], rep, tag, "repair")
        for cand in self.candidates.values():
            fb = cand.get("feedback") or {}
            if cand.get("from_llm") and fb and not fb.get("ok") and fb.get("error"):
                for tag, rep in repair_schema_errors(cand["sql"], fb.get("error"), self.schema_index):
                    self._enqueue(96, rep, tag, "repair")
            if int(example.get("row_count") or 0) <= 1 and fb.get("ok") and not fb.get("matches_example"):
                self._enqueue_semantic_repairs(cand["sql"], observation)

    def _enqueue_semantic_repairs(self, sql: str, observation: dict) -> None:
        if self.schema_index is None or not self.ranker.flags.get("use_semantic_repairs", True):
            return
        question = observation.get("task", {}).get("question", "")
        labels = (observation.get("example") or {}).get("columns") or []
        priorities = {
            "aggregate_projection": 96,
            "count_qualification": 97,
            "compare_average": 97,
            "frequency_order": 94,
            "extend_grouping": 94,
            "remove_ungrounded_filter": 93,
            "reduce_aggregate_joins": 90,
            "exact_cardinality": 95,
            "direct_entity_lookup": 97,
            "add_counted_relation": 96,
            "grouped_relation_count": 98,
            "inner_join_counts": 95,
            "exact_quoted_filters": 96,
            "complement_filter": 94,
            "rebuild_inner_joins": 93,
            "ground_aggregate_columns": 96,
            "alphabetical_sort_key": 97,
        }
        for tag, repair in semantic_repairs(sql, question, labels, self.schema_index):
            self._enqueue(priorities[tag], repair, tag)

    def _populate_repair_candidates(self, observation: dict) -> None:
        """Generate diagnosis-driven repair candidates for failing tasks."""
        if not self.ranker.flags.get("use_repair_loop", True):
            return
        question = observation.get("task", {}).get("question", "")
        example = observation.get("example") or {}
        ordered = bool(observation.get("ordered", False))
        exp_cols = example.get("columns") or []
        exp_rows = int(example.get("row_count") or 0)

        # Prioritize hints first if not checked
        for c in self.candidates.values():
            if c["source"] == "hint" and not c.get("feedback"):
                base_p = 90 + int(10 * c.get("hint_vote_frac", 0.0))
                if is_valid_readonly_sql(c["sql"], self.schema_index.table_names if self.schema_index else None):
                    self._enqueue(base_p, c["sql"], "unchecked_hint", "hint")

        # Diagnose every checked or raw candidate
        has_any_ok = any(c.get("feedback", {}).get("ok") for c in self.candidates.values())
        pool = sorted(
            self.candidates.values(),
            key=lambda x: (
                1 if x.get("feedback", {}).get("ok") else 0,
                x.get("hint_vote_frac", 0.0),
                1 if x["source"] == "hint" else 0,
            ),
            reverse=True,
        )
        for cand in pool:
            sql = cand["sql"]
            fb = cand.get("feedback") or {}
            if fb.get("ok"):
                self._enqueue_semantic_repairs(sql, observation)

            # 1. SQLite syntax / parse compat repairs & invalid FK join repairs
            for tag, rep in repair_sqlite_compat(sql, self.schema_index):
                self._enqueue(95, rep, tag, "repair")
            for tag, rep in repair_invalid_joins(sql, self.schema_index):
                self._enqueue(95, rep, tag, "repair")
            for tag, rep in repair_top_k_limit(sql, question, example, self.schema_index):
                self._enqueue(94, rep, tag, "repair")

            # 2. Schema errors (high priority for LLM outputs; deprioritize broken draft if executable candidate exists)
            if fb and not fb.get("ok") and fb.get("error"):
                if cand.get("from_llm"):
                    err_prio = 98
                elif has_any_ok and cand["source"] == "draft":
                    err_prio = 84
                else:
                    err_prio = 92
                for tag, rep in repair_schema_errors(sql, fb.get("error"), self.schema_index):
                    self._enqueue(err_prio, rep, tag, "repair")

            # 3. Projection alignment with example["columns"]
            got_rows = int(fb.get("row_count") or 0) if fb.get("ok") else -1
            got_cols = fb.get("columns") or []
            for tag, rep in align_projections_with_example(sql, example, self.schema_index):
                if fb.get("ok") and tag == "align_projection_order" and got_rows == exp_rows:
                    prio = 99
                elif fb.get("ok") and len(got_cols) != len(exp_cols):
                    prio = 97
                elif fb.get("ok"):
                    prio = 93
                else:
                    prio = 85
                self._enqueue(prio, rep, tag, "repair")

            # 4. Execution-feedback-targeted structural repairs
            if fb.get("ok"):
                for tag, rep in generate_structural_repairs(
                    sql, question, example, ordered, self.schema_index, fb
                ):
                    if tag == "count_distinct_to_star" and "distinct" in question.casefold():
                        continue
                    prio = 65
                    if tag == "add_distinct" and got_rows > exp_rows:
                        prio = 96
                    elif tag == "remove_distinct" and 0 < got_rows < exp_rows:
                        prio = 89
                    elif tag == "in_to_intersect":
                        prio = 91 if got_rows != exp_rows else 60
                    elif tag == "neq_join_to_except":
                        prio = 91 if got_rows != exp_rows else 60
                    elif tag == "case_insensitive_eq" and got_rows == 0 and exp_rows > 0:
                        prio = 94
                    elif tag == "prune_unused_joins" and got_rows < exp_rows:
                        prio = 91
                    elif tag == "add_groupby_sum_order" and got_rows == exp_rows:
                        prio = 89
                    elif tag == "swap_same_name_col_table" and got_rows == exp_rows:
                        prio = 88
                    elif tag == "flip_order_direction" and ordered and got_rows == exp_rows:
                        prio = 95
                    elif tag == "decorrelate_subquery_agg":
                        prio = 86
                    self._enqueue(prio, rep, tag, "repair")

    def _next_probe_action(self, observation: dict) -> dict | None:
        if not self.ranker.flags.get("use_probe", True) or not self.schema:
            return None
        if observation.get("remaining", 0) < 2:
            return None
        example = observation.get("example") or {}
        exp_rows = int(example.get("row_count") or 0)
        # Pick best executed candidate with 0 rows (when example > 0) or wrong values
        executed = [
            c for c in self.candidates.values()
            if c.get("feedback", {}).get("ok") and not c.get("feedback", {}).get("matches_example")
        ]
        executed.sort(
            key=lambda x: (
                1 if (x["feedback"].get("row_count", 0) == 0 and exp_rows > 0) else 0,
                x.get("hint_vote_frac", 0.0),
            ),
            reverse=True,
        )
        for cand in executed:
            for tbl, col, value_hint in extract_filter_targets(cand["sql"], self.schema_index):
                key = (tbl.casefold(), col.casefold())
                if key in self.probed_cols:
                    continue
                probe_sql = build_safe_probe_sql(tbl, col, self.schema, limit=8, value_hint=value_hint)
                if probe_sql:
                    act = {"tool": "execute", "sql": probe_sql}
                    if can_take_action(act, observation, self.used_identities):
                        self.pending_probe_target = (tbl, col, cand["sql"])
                        return act
        return None

    def _next_llm_repair_action(self, observation: dict) -> dict | None:
        if self.llm is None or self.llm.remaining() < 1 or observation.get("remaining", 0) < 1:
            return None
        q = observation.get("task", {}).get("question", "")
        ex = observation.get("example") or {}
        ord_flag = bool(observation.get("ordered", False))
        allowed = self.schema_index.table_names if self.schema_index else None
        checked_cands = [c for c in self.candidates.values() if c.get("feedback")]
        checked_cands.sort(
            key=lambda c: (
                1 if c.get("from_llm") else 0,
                1 if c.get("feedback", {}).get("ok") else 0,
                self.ranker.score(c, observation, self.schema_index, self.retrieval_items),
            ),
            reverse=True,
        )
        already_checked_canon = {c["canon"] for c in checked_cands}
        compare_attempts = self.ranker.flags.get("llm_compare_attempts", False)

        for step_name in ("llm_repair_1", "llm_synth", "llm_repair_2", "llm_synth_temp"):
            if step_name in self.llm_steps_done:
                continue
            if step_name in ("llm_synth", "llm_synth_temp"):
                if (
                    self.ranker.flags.get("use_llm_fewshot", True)
                    and self.retrieval_items is None
                    and observation.get("remaining", 0) >= 3
                ):
                    rq = sanitize_retrieve_query(q)
                    if rq:
                        act = self._emit_action({"tool": "retrieve", "query": rq}, observation)
                        if act:
                            return act
                self.llm_steps_done.append(step_name)
                few_shot = self.retrieval_items[:2] if self.retrieval_items else None
                temp = 0.0 if step_name == "llm_synth" else 0.4
                sql = self.llm.generate_synth(
                    q, self.schema, ex, ord_flag, allowed,
                    temperature=temp, probed_values=self.probed_cols, few_shot=few_shot,
                )
            else:
                self.llm_steps_done.append(step_name)
                if not checked_cands:
                    continue
                base_c = checked_cands[0]
                rflags = self._risk_flags(base_c["sql"], observation)
                sql = self.llm.generate_repair(
                    q, self.schema, ex, ord_flag, base_c["sql"], base_c.get("feedback"), rflags, allowed,
                    probed_values=self.probed_cols,
                    alternatives=checked_cands[1:3] if compare_attempts else None,
                )
            if sql and canonical_sql(sql) not in already_checked_canon:
                act = self._emit_action({"tool": "check", "sql": sql}, observation)
                if act:
                    self._register_candidate(sql, "repair")
                    self.candidates[canonical_sql(sql)]["from_llm"] = True
                    return act
        return None

    def act(self, observation: dict) -> dict:
        """Select the next tool action based on current observation and history."""
        if self.llm is None and self.ranker.flags.get("use_llm", True) and is_llm_configured():
            self.llm = TaskLLMBudget(str(observation.get("task", {}).get("id", "unknown")))
        self._perceive_history(observation)
        remaining = int(observation.get("remaining", 0))
        llm_rescue_only = bool(self.ranker.flags.get("llm_rescue_only", False))
        if remaining <= 0:
            return self._submit_best(observation)

        issue_sql = observation.get("issue_sql", "")
        history = observation.get("history", [])

        # Step 1: Mandatory check of exact original draft
        if not any(ev.get("tool") in ("execute", "check") and ev.get("sql") == issue_sql for ev in history):
            act = self._emit_action({"tool": "check", "sql": issue_sql}, observation)
            if act:
                return act

        # Step 2: Fetch fixed shared repair hints
        if self.hints is None:
            act = self._emit_action({"tool": "repair_hint"}, observation)
            if act:
                return act

        # Step 3: Check top-voted unchecked hint before/around schema
        unchecked_hints = sorted(
            [
                c for c in self.candidates.values()
                if c["source"] == "hint" and not c.get("feedback") and not self._already_checked(c["sql"])
            ],
            key=lambda x: (x.get("hint_vote_frac", 0.0), 1 if is_valid_readonly_sql(x["sql"]) else 0),
            reverse=True,
        )
        # If no hint has been checked yet, check the top hint immediately
        checked_hints = [c for c in self.candidates.values() if c["source"] == "hint" and c.get("feedback")]
        if unchecked_hints and not checked_hints:
            top_h = unchecked_hints[0]["sql"]
            if is_valid_readonly_sql(top_h):
                act = self._emit_action({"tool": "check", "sql": top_h}, observation)
                if act:
                    return act

        passing = [
            c for c in self.candidates.values()
            if c.get("feedback", {}).get("matches_example")
        ]

        # Step 4: Fetch schema when needed for repairs, low-row verification, or structural risk
        example = observation.get("example") or {}
        exp_row_count = int(example.get("row_count") or 0)
        needs_schema = False
        if self.schema is None and remaining >= 2:
            if not passing:
                needs_schema = True
            elif exp_row_count <= 1 or len(unchecked_hints) > 0:
                needs_schema = True
            else:
                # Check if any passing candidate has DISTINCT / JOIN / IS NOT NULL / projection mismatch
                for c in passing:
                    if "distinct" in c["sql"].casefold() or "join" in c["sql"].casefold() or "is not null" in c["sql"].casefold():
                        needs_schema = True
                        break
        if needs_schema:
            act = self._emit_action({"tool": "schema"}, observation)
            if act:
                return act

        # Branch A: At least one candidate passes public check -> verify alternatives & run cleaners
        if passing:
            # Check one more distinct hint if budget allows
            if unchecked_hints and remaining >= 2:
                for h_cand in unchecked_hints:
                    if is_valid_readonly_sql(h_cand["sql"], self.schema_index.table_names if self.schema_index else None):
                        act = self._emit_action({"tool": "check", "sql": h_cand["sql"]}, observation)
                        if act:
                            return act

            self._populate_cleaner_candidates(observation)
            self.repair_queue.sort(key=lambda x: x[0], reverse=True)
            # First apply only ultra-high-priority cleaners (align_projection_order >= 96, repair_invalid_joins >= 97)
            deterministic_priority = 91 if llm_rescue_only else 95
            while self.repair_queue and self.repair_queue[0][0] >= deterministic_priority:
                prio, sql, _, _ = self.repair_queue.pop(0)
                if sql not in self.checked_raw and canonical_sql(sql) not in {c["canon"] for c in self.candidates.values() if c.get("feedback")}:
                    act = self._emit_action({"tool": "check", "sql": sql}, observation)
                    if act:
                        return act

            # Reserve budget for LLM verification/synthesis on weak-evidence passes BEFORE low-priority cleaners
            if self.llm is not None and self.llm.remaining() >= 1 and remaining >= 1:
                top_pass = max(
                    passing,
                    key=lambda c: self.ranker.score(c, observation, self.schema_index, self.retrieval_items),
                )
                rflags = self._risk_flags(top_pass["sql"], observation)
                has_struct_risk = any(f in rflags for f in ("invalid_join_edge", "missing_question_table"))
                only_draft_passed = len(passing) == 1 and top_pass["source"] == "draft"
                weak_pass = (
                    exp_row_count == 0
                    or (exp_row_count == 1 and (has_struct_risk or only_draft_passed or "unrequested_distinct" in rflags))
                    or (bool(observation.get("ordered", False)) and exp_row_count <= 2 and len(passing) == 1 and remaining >= 2)
                    or ("order_by_id_when_alpha" in rflags)
                )
                if weak_pass and "branch_a_gen" not in self.llm_steps_done:
                    q = observation.get("task", {}).get("question", "")
                    ord_flag = bool(observation.get("ordered", False))
                    allowed = self.schema_index.table_names if self.schema_index else None
                    compare_attempts = self.ranker.flags.get("llm_compare_attempts", False)
                    if not has_struct_risk and not compare_attempts:
                        if (
                            self.ranker.flags.get("use_llm_fewshot", True)
                            and self.retrieval_items is None
                            and remaining >= 3
                        ):
                            rq = sanitize_retrieve_query(q)
                            if rq:
                                act = self._emit_action({"tool": "retrieve", "query": rq}, observation)
                                if act:
                                    return act
                    self.llm_steps_done.append("branch_a_gen")
                    if has_struct_risk or compare_attempts:
                        alternatives = sorted(
                            (candidate for candidate in self.candidates.values()
                             if candidate is not top_pass and candidate.get("feedback")),
                            key=lambda c: self.ranker.score(c, observation, self.schema_index, self.retrieval_items),
                            reverse=True,
                        )
                        llm_sql = self.llm.generate_repair(
                            q, self.schema, example, ord_flag, top_pass["sql"], top_pass.get("feedback"),
                            rflags, allowed, probed_values=self.probed_cols,
                            alternatives=alternatives[:2] if compare_attempts else None,
                        )
                    else:
                        few_shot = self.retrieval_items[:2] if self.retrieval_items else None
                        llm_sql = self.llm.generate_synth(
                            q, self.schema, example, ord_flag, allowed,
                            probed_values=self.probed_cols, few_shot=few_shot,
                        )
                    if llm_sql and canonical_sql(llm_sql) not in {c["canon"] for c in self.candidates.values() if c.get("feedback")}:
                        act = self._emit_action({"tool": "check", "sql": llm_sql}, observation)
                        if act:
                            self._register_candidate(llm_sql, "repair")
                            self.candidates[canonical_sql(llm_sql)]["from_llm"] = True
                            return act

            while self.repair_queue:
                prio, sql, _, _ = self.repair_queue.pop(0)
                if prio < 75:
                    break
                if sql not in self.checked_raw and canonical_sql(sql) not in {c["canon"] for c in self.candidates.values() if c.get("feedback")}:
                    act = self._emit_action({"tool": "check", "sql": sql}, observation)
                    if act:
                        return act

            if (
                self.ranker.flags.get("use_retrieve", True)
                and self.retrieval_items is None
                and remaining >= 1
                and (len(passing) > 1 or exp_row_count <= 1)
            ):
                q = sanitize_retrieve_query(observation.get("task", {}).get("question", ""))
                act = self._emit_action({"tool": "retrieve", "query": q}, observation)
                if act:
                    return act

            return self._submit_best(observation)

        # Branch B: No candidate passes public check yet -> diagnosis-driven repair loop
        self._populate_repair_candidates(observation)
        self.repair_queue.sort(key=lambda x: x[0], reverse=True)

        while self.repair_queue:
            prio, sql, _, _ = self.repair_queue[0]
            has_zero_miss = any(
                fb.get("ok") and not fb.get("matches_example") and (
                    (int(fb.get("row_count") or 0) == 0 and exp_row_count > 0)
                    or (int(fb.get("row_count") or 0) == 1 and fb.get("rows") == [[0]] and example.get("rows") != [[0]])
                )
                for fb in (c.get("feedback") or {} for c in self.candidates.values())
            )
            # Probe filtered DB values FIRST on 0-row / 0-count misses (if prio < 95) so LLM sees real DB values
            if has_zero_miss and prio < 95:
                probe_act = self._next_probe_action(observation)
                if probe_act is not None:
                    act = self._emit_action(probe_act, observation)
                    if act:
                        return act
            # Guarantee LLM runs once budget drops to <= 4 or after top deterministic repairs (prio < 93)
            if self.llm is not None and self.llm.remaining() >= 1:
                should_generate = (
                    prio < 91 or remaining <= 2
                ) if llm_rescue_only else (
                    prio < 93
                    or (remaining <= 4 and "llm_repair_1" not in self.llm_steps_done)
                    or (remaining <= 3 and "llm_synth" not in self.llm_steps_done)
                )
                if should_generate:
                    llm_act = self._next_llm_repair_action(observation)
                    if llm_act is not None:
                        return llm_act
            if not has_zero_miss and prio < 91:
                probe_act = self._next_probe_action(observation)
                if probe_act is not None:
                    act = self._emit_action(probe_act, observation)
                    if act:
                        return act
            self.repair_queue.pop(0)
            if sql not in self.checked_raw and canonical_sql(sql) not in {c["canon"] for c in self.candidates.values() if c.get("feedback")}:
                act = self._emit_action({"tool": "check", "sql": sql}, observation)
                if act:
                    return act

        # Invoke LLM if queue emptied without checking
        if self.llm is not None and self.llm.remaining() >= 1:
            llm_act = self._next_llm_repair_action(observation)
            if llm_act is not None:
                return llm_act

        # Try value probe if queue emptied
        probe_act = self._next_probe_action(observation)
        if probe_act is not None:
            act = self._emit_action(probe_act, observation)
            if act:
                return act

        # Optional retrieval call if still unresolved
        if self.ranker.flags.get("use_retrieve", True) and self.retrieval_items is None and remaining >= 1:
            q = sanitize_retrieve_query(observation.get("task", {}).get("question", ""))
            act = self._emit_action({"tool": "retrieve", "query": q}, observation)
            if act:
                return act

        return self._submit_best(observation)


def create_agent(checkpoint=None):
    """Official MP3 agent factory entry point."""
    ranker = _get_ranker(checkpoint)
    return SQLRepairAgent(ranker)
