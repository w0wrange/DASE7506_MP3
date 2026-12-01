"""SQLGlot-based AST inspection, schema-guided repairs, and generalization cleaners."""
from collections import Counter, deque
import difflib
import re
import sqlglot
from sqlglot import exp

from safety import is_valid_readonly_sql, strip_comments_and_parse


def canonical_sql(sql: str) -> str:
    """Return normalized SQL string for deduplication and voting."""
    tree = strip_comments_and_parse(sql)
    if tree is None:
        return " ".join(str(sql or "").strip().split()).rstrip(";")
    try:
        return tree.sql(dialect="sqlite")
    except Exception:
        return " ".join(sql.strip().split()).rstrip(";")


def _norm_ident(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").casefold())


def _token_set(name: str) -> set[str]:
    parts = re.split(r"[^a-z0-9]+", (name or "").casefold())
    return {p for p in parts if p}


class SchemaIndex:
    """Fast lookup and FK-path graph over the task database schema."""

    def __init__(self, schema: list[dict] | None):
        self.schema = schema or []
        self.tables: dict[str, str] = {}
        self.table_cols: dict[str, dict[str, str]] = {}
        self.col_to_tables: dict[str, list[str]] = {}
        self.col_types: dict[tuple[str, str], str] = {}
        self.pk_cols: dict[str, list[str]] = {}
        self.fk_adj: dict[str, list[tuple[str, str, str]]] = {}

        for tbl in self.schema:
            tname = tbl["name"]
            tlow = tname.casefold()
            self.tables[tlow] = tname
            self.table_cols[tlow] = {}
            self.pk_cols[tlow] = []
            self.fk_adj.setdefault(tlow, [])
            for col in tbl.get("columns", []):
                cname = col["name"]
                clow = cname.casefold()
                self.table_cols[tlow][clow] = cname
                self.col_to_tables.setdefault(clow, []).append(tname)
                self.col_types[(tlow, clow)] = (col.get("type") or "").upper()
                if col.get("pk", 0):
                    self.pk_cols[tlow].append(cname)

        for tbl in self.schema:
            tlow = tbl["name"].casefold()
            for fk in tbl.get("foreign_keys", []):
                tgt = fk["table"].casefold()
                if tgt in self.tables:
                    self.fk_adj[tlow].append((fk["from"], self.tables[tgt], fk["to"]))
                    self.fk_adj.setdefault(tgt, []).append((fk["to"], tbl["name"], fk["from"]))

        # Add implicit PK-to-same-name-column edges if no explicit FK connects them
        for clow, owners in self.col_to_tables.items():
            if len(owners) < 2:
                continue
            pk_owners = [o for o in owners if clow in {p.casefold() for p in self.pk_cols[o.casefold()]}]
            if len(pk_owners) == 1:
                src = pk_owners[0]
                src_low = src.casefold()
                src_col = self.table_cols[src_low][clow]
                existing_targets = {edge[1].casefold() for edge in self.fk_adj.get(src_low, [])}
                for dst in owners:
                    dst_low = dst.casefold()
                    if dst_low == src_low or dst_low in existing_targets:
                        continue
                    dst_col = self.table_cols[dst_low][clow]
                    self.fk_adj[src_low].append((src_col, dst, dst_col))
                    self.fk_adj[dst_low].append((dst_col, src, src_col))

    @property
    def table_names(self) -> set[str]:
        return set(self.tables.values())

    def match_table(self, raw: str) -> str | None:
        low = (raw or "").casefold()
        if low in self.tables:
            return self.tables[low]
        norm = _norm_ident(raw)
        for tlow, orig in self.tables.items():
            if _norm_ident(tlow) == norm or _norm_ident(tlow) + "s" == norm or norm + "s" == _norm_ident(tlow):
                return orig
        best = difflib.get_close_matches(low, list(self.tables.keys()), n=1, cutoff=0.72)
        return self.tables[best[0]] if best else None

    def match_column_in_table(self, table: str, raw_col: str) -> str | None:
        tlow = (table or "").casefold()
        cols = self.table_cols.get(tlow, {})
        if not cols:
            return None
        clow = (raw_col or "").casefold()
        if clow in cols:
            return cols[clow]
        norm = _norm_ident(raw_col)
        for k, orig in cols.items():
            if _norm_ident(k) == norm:
                return orig
        best = difflib.get_close_matches(clow, list(cols.keys()), n=1, cutoff=0.72)
        return cols[best[0]] if best else None

    def find_tables_with_column(self, raw_col: str) -> list[tuple[str, str]]:
        clow = (raw_col or "").casefold()
        if clow in self.col_to_tables:
            return [(t, self.table_cols[t.casefold()][clow]) for t in self.col_to_tables[clow]]
        norm = _norm_ident(raw_col)
        matches = []
        for tlow, cols in self.table_cols.items():
            for k, orig in cols.items():
                if _norm_ident(k) == norm:
                    matches.append((self.tables[tlow], orig))
        if matches:
            return matches
        # Fuzzy fallback across all columns
        all_pairs = [(self.tables[tlow], orig, k) for tlow, cols in self.table_cols.items() for k, orig in cols.items()]
        best_score = 0.0
        best_matches = []
        rtok = _token_set(raw_col)
        for tname, orig, k in all_pairs:
            ratio = difflib.SequenceMatcher(None, clow, k).ratio()
            ktok = _token_set(k)
            jac = len(rtok & ktok) / max(1, len(rtok | ktok))
            sc = 0.65 * ratio + 0.35 * jac
            if sc > best_score and sc >= 0.68:
                best_score = sc
                best_matches = [(tname, orig)]
            elif abs(sc - best_score) < 1e-6 and sc >= 0.68:
                best_matches.append((tname, orig))
        return best_matches

    def shortest_join_path(self, src_tables: list[str], target_table: str) -> list[tuple[str, str, str, str]] | None:
        """BFS shortest FK join path from any table in src_tables to target_table."""
        tgt_low = target_table.casefold()
        src_lows = [s.casefold() for s in src_tables if s.casefold() in self.tables]
        if tgt_low in src_lows:
            return []
        visited = set(src_lows)
        queue = deque((s, []) for s in src_lows)
        while queue:
            curr, path = queue.popleft()
            if len(path) >= 3:
                continue
            for from_col, nxt_orig, to_col in self.fk_adj.get(curr, []):
                nxt_low = nxt_orig.casefold()
                step = (self.tables[curr], from_col, nxt_orig, to_col)
                new_path = path + [step]
                if nxt_low == tgt_low:
                    return new_path
                if nxt_low not in visited:
                    visited.add(nxt_low)
                    queue.append((nxt_low, new_path))
        return None


def resolve_alias_map(select_node: exp.Select) -> dict[str, tuple[str, str]]:
    """Map lowercase alias/table reference -> (real_table_name, qualifier_in_sql)."""
    alias_map: dict[str, tuple[str, str]] = {}
    from_clause = select_node.args.get("from")
    sources = []
    if from_clause and isinstance(from_clause.this, exp.Table):
        sources.append(from_clause.this)
    for join in select_node.args.get("joins") or []:
        if isinstance(join.this, exp.Table):
            sources.append(join.this)
    for tbl in sources:
        tname = tbl.name
        alias = tbl.alias or tname
        if tname:
            alias_map[tname.casefold()] = (tname, alias)
        if alias:
            alias_map[alias.casefold()] = (tname, alias)
    return alias_map


def bound_query_key(sql: str, schema: SchemaIndex) -> str | None:
    """Identify flat queries that differ only in physical identifier spelling or table aliases."""
    tree = strip_comments_and_parse(sql)
    if not isinstance(tree, exp.Select) or sum(1 for _ in tree.find_all(exp.Select)) != 1:
        return None
    joins = tree.args.get("joins") or []
    if any(join.args.get("using") or join.args.get("method") for join in joins):
        return None
    tables = list(tree.find_all(exp.Table))
    if not tables:
        return None
    names = {}
    for idx, table in enumerate(tables):
        physical = table.name.casefold()
        alias = table.alias_or_name.casefold()
        if (physical not in schema.tables or alias in names or table.db or table.catalog
                or not table.name.isascii() or not table.alias_or_name.isascii()
                or not isinstance(table.this, exp.Identifier)):
            return None
        names[alias] = physical, f"_t{idx}"
    for column in tree.find_all(exp.Column):
        if column.db or column.catalog or not column.name.isascii() or not column.table.isascii():
            return None
        name = column.name.casefold()
        if column.table:
            binding = names.get(column.table.casefold())
            if binding is None or (name != "*" and name not in schema.table_cols[binding[0]]):
                return None
        else:
            candidates = [binding for binding in names.values() if name in schema.table_cols[binding[0]]]
            if len(candidates) != 1:
                return None
            # Unqualified ORDER BY and GROUP BY references can target output aliases.
            if any(projection.alias.casefold() == name for projection in tree.expressions if projection.alias):
                return None
            binding = candidates[0]
        if name != "*":
            column.set("this", exp.to_identifier(name, quoted=True))
        column.set("table", exp.to_identifier(binding[1], quoted=True))
    for table in tables:
        physical, alias = names[table.alias_or_name.casefold()]
        table.set("this", exp.to_identifier(physical, quoted=True))
        table.set("alias", exp.TableAlias(this=exp.to_identifier(alias, quoted=True)))
    return tree.sql(dialect="sqlite")


def question_cues(question: str) -> dict[str, bool]:
    """Detect semantic cues in natural language question."""
    q = (question or "").casefold()
    words = set(re.findall(r"[a-z0-9_]+", q))
    return {
        "wants_distinct": bool(
            words & {"distinct", "unique", "different", "uniquely", "distinctly"}
            or "without duplicates" in q
            or "no duplicates" in q
        ),
        "wants_not_null": bool(
            "not null" in q
            or "non-null" in q
            or "non null" in q
            or "missing" in q
            or "empty" in q
            or "not blank" in q
            or "known" in q
        ),
        "wants_both": "both" in words,
        "wants_negation": bool(words & {"not", "never", "without", "except", "no", "none", "neither", "nor"}),
        "wants_asc": bool(words & {"ascending", "alphabetical", "alphabetically", "lowest", "least", "youngest", "smallest", "minimum", "min", "earliest", "oldest", "shortest", "cheapest", "first"}),
        "wants_desc": bool(words & {"descending", "highest", "most", "largest", "biggest", "maximum", "max", "latest", "newest", "longest", "expensive", "top", "greatest"}),
        "wants_limit1": bool(words & {"most", "least", "highest", "lowest", "largest", "smallest", "youngest", "oldest", "earliest", "latest", "cheapest", "top", "best", "worst", "greatest"}),
    }


def _emit_if_valid(tree: exp.Expression, schema_index: SchemaIndex | None = None) -> str | None:
    try:
        sql = tree.sql(dialect="sqlite")
    except Exception:
        return None
    allowed = schema_index.table_names if schema_index and schema_index.table_names else None
    if is_valid_readonly_sql(sql, allowed):
        return sql
    return None


def repair_sqlite_compat(sql: str, schema_index: SchemaIndex | None = None) -> list[tuple[str, str]]:
    """Fix SQLite-incompatible constructs like > ALL (...), > ANY (...), YEAR(x)."""
    out: list[tuple[str, str]] = []
    tree = strip_comments_and_parse(sql)
    if tree is None:
        # Try stripping trailing markdown fences or stray text if any
        cleaned = sql.strip()
        m = re.search(r"```(?:sql)?\s*(.*?)```", cleaned, flags=re.S | re.I)
        if m:
            cleaned = m.group(1).strip()
        cleaned = re.sub(r"\s+(?:YEAR)\s*\(([^()]+)\)", r" CAST(STRFTIME('%Y', \1) AS INTEGER)", cleaned, flags=re.I)
        if cleaned != sql:
            t2 = strip_comments_and_parse(cleaned)
            if t2 is not None:
                s = _emit_if_valid(t2, schema_index)
                if s:
                    out.append(("sqlite_fence_or_year", s))
        return out

    # 1. Rewrite ALL / ANY quantifiers
    modified = tree.copy()
    changed_quant = False
    cmp_to_agg_all = {
        exp.GT: exp.Max,
        exp.GTE: exp.Max,
        exp.LT: exp.Min,
        exp.LTE: exp.Min,
    }
    cmp_to_agg_any = {
        exp.GT: exp.Min,
        exp.GTE: exp.Min,
        exp.LT: exp.Max,
        exp.LTE: exp.Max,
    }
    for node in list(modified.walk()):
        if isinstance(node, (exp.GT, exp.GTE, exp.LT, exp.LTE, exp.EQ)):
            rhs = node.expression
            if isinstance(rhs, (exp.All, exp.Any)):
                inner = rhs.this
                if isinstance(inner, exp.Subquery):
                    inner_sel = inner.this
                else:
                    inner_sel = inner
                if isinstance(inner_sel, exp.Select) and inner_sel.expressions:
                    if isinstance(node, exp.EQ) and isinstance(rhs, exp.Any):
                        in_node = exp.In(this=node.this.copy(), query=exp.Subquery(this=inner_sel.copy()))
                        node.replace(in_node)
                        changed_quant = True
                    else:
                        mapping = cmp_to_agg_all if isinstance(rhs, exp.All) else cmp_to_agg_any
                        agg_cls = mapping.get(type(node))
                        if agg_cls is not None:
                            new_sel = inner_sel.copy()
                            first_proj = new_sel.expressions[0]
                            if isinstance(first_proj, exp.Alias):
                                first_proj = first_proj.this
                            new_sel.set("expressions", [agg_cls(this=first_proj.copy())])
                            node.set("expression", exp.Subquery(this=new_sel))
                            changed_quant = True
    if changed_quant:
        s = _emit_if_valid(modified, schema_index)
        if s:
            out.append(("rewrite_all_any_subquery", s))

    # 2. Rewrite YEAR(col) -> CAST(STRFTIME('%Y', col) AS INTEGER)
    mod_year = tree.copy()
    changed_year = False
    for node in list(mod_year.find_all(exp.Year, exp.Anonymous)):
        if isinstance(node, exp.Year) or (isinstance(node, exp.Anonymous) and (node.name or "").upper() == "YEAR"):
            arg = node.this if isinstance(node, exp.Year) else (node.expressions[0] if node.expressions else None)
            if arg is not None:
                repl = exp.Cast(
                    this=exp.Anonymous(this="STRFTIME", expressions=[exp.Literal.string("%Y"), arg.copy()]),
                    to=exp.DataType.build("INTEGER"),
                )
                node.replace(repl)
                changed_year = True
    if changed_year:
        s = _emit_if_valid(mod_year, schema_index)
        if s:
            out.append(("rewrite_year_strftime", s))

    return out


def _expr_label(expr: exp.Expression) -> str:
    if isinstance(expr, exp.Alias):
        return expr.alias
    if isinstance(expr, exp.Column):
        return expr.name
    return expr.sql(dialect="sqlite")


def _infer_col_type_from_example(example_rows: list[list], idx: int) -> str:
    vals = [r[idx] for r in example_rows if idx < len(r) and r[idx] is not None]
    if not vals:
        return "unknown"
    if all(isinstance(v, (int, float)) for v in vals):
        return "num"
    if all(isinstance(v, str) for v in vals):
        return "str"
    return "mixed"


def _infer_expr_type(expr: exp.Expression, alias_map: dict, schema_index: SchemaIndex | None) -> str:
    inner = expr.this if isinstance(expr, exp.Alias) else expr
    if isinstance(inner, (exp.Count, exp.Sum, exp.Avg)):
        return "num"
    if isinstance(inner, exp.Column) and schema_index:
        tbl_key = (inner.table or "").casefold()
        real_tbl = alias_map[tbl_key][0] if tbl_key in alias_map else None
        if real_tbl is None and len(alias_map) == 1:
            real_tbl = next(iter(alias_map.values()))[0]
        if real_tbl:
            ctype = schema_index.col_types.get((real_tbl.casefold(), inner.name.casefold()), "")
            if any(k in ctype for k in ("INT", "REAL", "NUM", "DEC", "FLOAT", "DOUBLE")):
                return "num"
            if any(k in ctype for k in ("CHAR", "TEXT", "VARCHAR", "STR", "DATE")):
                return "str"
    return "unknown"


def _synthesize_projection(target_name: str, select_node: exp.Select, alias_map: dict, schema_index: SchemaIndex | None) -> exp.Expression | None:
    low = (target_name or "").strip().casefold()
    if low in ("count(*)", "count( * )", "count"):
        return exp.Count(this=exp.Star())
    m = re.match(r"^(count|sum|avg|min|max)\s*\(\s*(distinct\s+)?([^()]+)\s*\)$", low)
    if m:
        fn, dist, arg = m.groups()
        cls_map = {"count": exp.Count, "sum": exp.Sum, "avg": exp.Avg, "min": exp.Min, "max": exp.Max}
        cls = cls_map[fn]
        if arg.strip() == "*":
            return cls(this=exp.Star())
        col_part = arg.strip().split(".")[-1]
        for alias_tbl, (real_tbl, qual) in alias_map.items():
            if schema_index:
                mc = schema_index.match_column_in_table(real_tbl, col_part)
                if mc:
                    col_node = exp.Column(this=exp.to_identifier(mc), table=exp.to_identifier(qual))
                    inner = exp.Distinct(expressions=[col_node]) if dist else col_node
                    return cls(this=inner)
        col_node = exp.Column(this=exp.to_identifier(col_part))
        return cls(this=exp.Distinct(expressions=[col_node]) if dist else col_node)
    # Plain column name lookup in joined tables
    if schema_index:
        for _, (real_tbl, qual) in alias_map.items():
            mc = schema_index.match_column_in_table(real_tbl, target_name)
            if mc:
                return exp.Column(this=exp.to_identifier(mc), table=exp.to_identifier(qual))
    return None


def _aggregate_signature(expression: exp.Expression) -> tuple[str, bool, str] | None:
    if isinstance(expression, exp.Alias):
        expression = expression.this
    if not isinstance(expression, (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max)):
        return None
    argument = expression.this
    distinct = isinstance(argument, exp.Distinct)
    if distinct:
        if len(argument.expressions) != 1:
            return None
        argument = argument.expressions[0]
    if isinstance(argument, exp.Star):
        name = "*"
    elif isinstance(argument, exp.Column):
        name = argument.name.casefold()
    else:
        name = ""
    return expression.key, distinct, name


def expected_aggregate(label: str) -> tuple[str, bool, str] | None:
    """Read an unambiguous aggregate from a public example's column heading."""
    match = re.fullmatch(
        r"(count|sum|avg|min|max)\s*\(\s*(distinct\s+)?(?:[\w]+\.)?([\w]+|\*)\s*\)",
        label.strip().casefold(),
    )
    if not match:
        return None
    function, distinct, column = match.groups()
    return function, bool(distinct), column


def projection_agreement(expression: exp.Expression, label: str) -> float:
    signature = expected_aggregate(label)
    if signature:
        return 1.0 if _aggregate_signature(expression) == signature else -1.0
    inner = expression.this if isinstance(expression, exp.Alias) else expression
    if isinstance(inner, exp.Column):
        return float(inner.name.casefold() == label.casefold())
    return 0.0


def repair_aggregate_projections(
    tree: exp.Select, labels: list[str], schema_index: SchemaIndex,
) -> exp.Select | None:
    if len(tree.expressions) != len(labels):
        return None
    aliases = list(dict.fromkeys(resolve_alias_map(tree).values()))
    updated = tree.copy()
    changed = False
    for expression, label in zip(updated.expressions, labels):
        target = expected_aggregate(label)
        if not target or _aggregate_signature(expression) == target:
            continue
        inner = expression.this if isinstance(expression, exp.Alias) else expression
        if isinstance(inner, exp.Column) and any(
            projection_agreement(expression, other) == 1 for other in labels
        ):
            continue
        function, distinct, column = target
        if column == "*":
            argument = exp.Star()
        else:
            owners = [
                (qualifier, schema_index.table_cols[table.casefold()][column])
                for table, qualifier in aliases
                if column in schema_index.table_cols.get(table.casefold(), {})
            ]
            if len(owners) != 1:
                continue
            qualifier, name = owners[0]
            argument = exp.column(name, table=qualifier, quoted=True)
        if distinct:
            argument = exp.Distinct(expressions=[argument])
        function_class = {"count": exp.Count, "sum": exp.Sum, "avg": exp.Avg,
                          "min": exp.Min, "max": exp.Max}[function]
        replacement = function_class(this=argument)
        if isinstance(expression, exp.Alias):
            expression.set("this", replacement)
        else:
            expression.replace(replacement)
        changed = True
    return updated if changed else None


def _frequency_order(tree: exp.Select, question: str) -> exp.Select | None:
    frequency = re.search(
        r"\b(?:most common|least common|(?:largest|greatest|highest|smallest|lowest|least|fewest) "
        r"(?:number|count)|(?:most|fewest) \w+(?:\s+\w+)?\s*[?.]?$)",
        question.casefold(),
    )
    projections = [
        expression.this if isinstance(expression, exp.Alias) else expression
        for expression in tree.expressions
    ]
    columns = [p for p in projections if isinstance(p, exp.Column)]
    if not frequency or not columns or tree.args.get("having") or tree.args.get("offset"):
        return None
    if any(not isinstance(p, (exp.Column, exp.Count)) for p in projections):
        return None
    order = tree.args.get("order")
    if order and any(isinstance(node, exp.Count) for node in order.walk()) and tree.args.get("group"):
        return None
    updated = tree.copy()
    if not tree.args.get("group"):
        updated.set("group", exp.Group(expressions=[col.copy() for col in columns]))
    desc = not any(word in frequency.group() for word in ("least", "fewest", "smallest", "lowest"))
    updated.set("order", exp.Order(expressions=[exp.Ordered(this=exp.Count(this=exp.Star()), desc=desc)]))
    if tree.args.get("limit") is None:
        top = re.search(r"\btop\s+(\d+)\b", question.casefold())
        updated.set("limit", exp.Limit(expression=exp.Literal.number(int(top[1]) if top else 1)))
    return updated


def _ungrounded_filter_variants(tree: exp.Select, question: str) -> list[exp.Select]:
    where = tree.args.get("where")
    if not where:
        return []
    parts = _split_and(where.this)
    if len(parts) < 2:
        return []
    question_words = " " + " ".join(re.findall(r"\w+", question.casefold())) + " "
    grounded = []
    for predicate in parts:
        if not isinstance(predicate, (exp.EQ, exp.NEQ, exp.Like, exp.Not)):
            grounded.append(None)
            continue
        literal = next(predicate.find_all(exp.Literal), None)
        if literal is None or not literal.is_string or len(literal.this.strip()) < 3:
            grounded.append(None)
            continue
        words = " " + " ".join(re.findall(r"\w+", literal.this.casefold())) + " "
        grounded.append(words in question_words)
    if True not in grounded or False not in grounded:
        return []
    revised = []
    ungrounded = {idx for idx, flag in enumerate(grounded) if flag is False}
    variants = [ungrounded] if len(ungrounded) > 1 else []
    variants.extend({idx} for idx in sorted(ungrounded))
    for removed in variants:
        updated = tree.copy()
        updated.set("where", exp.Where(this=_join_and([
            part.copy() for i, part in enumerate(parts) if i not in removed
        ])))
        unused = set(_unused_join_indices(updated, None))
        if unused:
            updated.set("joins", [j for idx, j in enumerate(updated.args["joins"]) if idx not in unused])
        revised.append(updated)
    return revised


_QUANTITIES = {word: number for number, word in enumerate(
    ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
)}


def _count_qualification(tree: exp.Select, question: str) -> exp.Select | None:
    qualifier = re.search(
        r"\b(?:that (?:have|contain|include)|having|with)\s+"
        r"(at least|at most|exactly|more than|fewer than|less than)\s+(\d+|\w+)\b",
        question.casefold(),
    )
    if not qualifier or len(tree.expressions) != 1 or tree.args.get("having"):
        return None
    if re.match(r"\s+(?:distinct|different|unique)\b", question.casefold()[qualifier.end():]):
        return None
    projection = tree.expressions[0].unalias()
    if not isinstance(projection, exp.Column):
        return None
    operator, token = qualifier.groups()
    number = int(token) if token.isdecimal() else _QUANTITIES.get(token)
    if number is None:
        return None
    updated = tree.copy()
    where = updated.args.get("where")
    if where:
        predicate = where.this
        subquery = predicate.args.get("query") if isinstance(predicate, exp.In) else None
        other_table = subquery.this if isinstance(subquery, exp.Subquery) else None
        if not isinstance(other_table, exp.Select) or not other_table.args.get("having"):
            return None
        updated.set("where", None)
    updated.set("distinct", None)
    updated.set("group", exp.Group(expressions=[projection.copy()]))
    comparison = {"at least": exp.GTE, "at most": exp.LTE, "exactly": exp.EQ,
                  "more than": exp.GT, "fewer than": exp.LT, "less than": exp.LT}[operator]
    updated.set("having", exp.Having(this=comparison(
        this=exp.Count(this=exp.Star()), expression=exp.Literal.number(number),
    )))
    return updated


def _average_predicates(tree: exp.Select, question: str, schema: SchemaIndex) -> list[exp.Select]:
    match = re.search(
        r"\b(older|younger|above|below|higher|lower|greater|less|more|fewer)"
        r"(?:\s+than)?\s+(?:the\s+)?average\b", question.casefold(),
    )
    source = tree.args.get("from")
    if (not match or tree.args.get("joins") or tree.args.get("where")
            or source is None or not isinstance(source.this, exp.Table)):
        return []
    table = source.this
    column_names = schema.table_cols.get(table.name.casefold(), {})
    if match[1] in ("older", "younger"):
        candidates = [column_names["age"]] if "age" in column_names else []
    else:
        question_tokens = _token_set(question)
        candidates = [
            original for low, original in column_names.items()
            if _token_set(low) <= question_tokens and not low.endswith("id")
            and any(part in schema.col_types.get((table.name.casefold(), low), "")
                    for part in ("INT", "REAL", "NUM", "FLOAT", "DECIMAL"))
        ]
    if len(candidates) != 1:
        return []
    column = candidates[0]
    outer_name = table.alias_or_name
    inner_name = "__average_source"
    subquery = exp.select(exp.Avg(this=exp.column(column, table=inner_name, quoted=True))).from_(
        exp.Table(this=exp.to_identifier(table.name, quoted=True), alias=exp.TableAlias(
            this=exp.to_identifier(inner_name),
        ))
    )
    comparison = exp.LT if match[1] in ("younger", "below", "lower", "less", "fewer") else exp.GT
    group = tree.args.get("group")
    subqueries = [subquery]
    if group and group.expressions and all(isinstance(item, exp.Column) for item in group.expressions):
        correlation = _join_and([
            exp.EQ(this=exp.column(item.name, table=inner_name, quoted=True),
                   expression=exp.column(item.name, table=outer_name, quoted=True))
            for item in group.expressions
        ])
        subqueries.append(subquery.copy().where(correlation))
    return [
        tree.copy().where(comparison(this=exp.column(column, table=outer_name, quoted=True),
                                     expression=exp.Subquery(this=inner)))
        for inner in subqueries
    ]


def _extend_grouping(tree: exp.Select, question: str, schema: SchemaIndex) -> exp.Select | None:
    scope = re.search(r"\b(?:for each|per|for every)\s+(\w+)\b", question.casefold())
    if not scope or not tree.args.get("having"):
        return None
    group = tree.args.get("group")
    if group is None or not any(isinstance(item, exp.Column) for item in group.expressions):
        return None
    entity = scope[1].removesuffix("s")
    key_names = {entity, entity + "id", entity + "_id", entity + "_code"}
    present = {column.name.casefold() for column in group.find_all(exp.Column)}
    if key_names & present:
        return None
    keys = [
        (qualifier, original)
        for table, qualifier in dict.fromkeys(resolve_alias_map(tree).values())
        for name, original in schema.table_cols.get(table.casefold(), {}).items()
        if name in key_names
    ]
    if len(keys) != 1:
        return None
    qualifier, name = keys[0]
    updated = tree.copy()
    updated.args["group"].append("expressions", exp.column(name, table=qualifier, quoted=True))
    return updated


def _exact_cardinalities(tree: exp.Select, question: str) -> exp.Select | None:
    question = question.casefold()
    if re.search(r"\b(?:at least|at most|more than|less than|fewer than|or more|no fewer|minimum)\b", question):
        return None
    updated = tree.copy()
    changed = False
    tokens = {**_QUANTITIES, **{value: int(value) for value in re.findall(r"\b[0-9]{1,3}\b", question)}}
    requested = {
        count for token, count in tokens.items()
        if re.search(rf"\b{token}\s+[a-z][a-z_-]*s?\b", question)
    }
    for having in updated.find_all(exp.Having):
        for condition in list(having.find_all(exp.GTE, exp.LTE)):
            if (isinstance(condition.this, exp.Count) and isinstance(condition.expression, exp.Literal)
                    and condition.expression.is_int and int(condition.expression.this) in requested):
                condition.replace(exp.EQ(this=condition.this.copy(), expression=condition.expression.copy()))
                changed = True
    return updated if changed else None


def _direct_entity_lookup(tree: exp.Select, question: str, schema: SchemaIndex) -> exp.Select | None:
    where = tree.args.get("where")
    projections = [p.unalias() for p in tree.expressions]
    if (not tree.args.get("joins") or where is None or not isinstance(where.this, exp.EQ)
            or tree.args.get("group") or tree.args.get("having") or tree.args.get("order")
            or not projections or not all(isinstance(p, exp.Column) for p in projections)):
        return None
    predicate = where.this
    if (not isinstance(predicate.this, exp.Column) or not isinstance(predicate.expression, exp.Literal)
            or not predicate.expression.is_string):
        return None
    aliases = resolve_alias_map(tree)
    qualifiers = {column.table.casefold() for column in projections if column.table}
    if len(qualifiers) != 1:
        return None
    qualifier_key = next(iter(qualifiers))
    if qualifier_key not in aliases or predicate.this.table.casefold() == qualifier_key:
        return None
    table, qualifier = aliases[qualifier_key]
    entity = table.casefold().removesuffix("s")
    if not re.fullmatch(r"[a-z]+", entity):
        return None
    value = predicate.expression.this
    if not re.search(rf"\b{entity}\s+['\"]?{re.escape(value.casefold())}\b", question.casefold()):
        return None
    names = schema.table_cols.get(table.casefold(), {})
    name = names.get(entity + "_name") or names.get(entity + "name") or names.get("name")
    names_ending_in_name = [column for low, column in names.items() if low.endswith("name")]
    if not name and len(names_ending_in_name) == 1:
        name = names_ending_in_name[0]
    if not name or any(column.name.casefold() not in names for column in projections):
        return None
    source = exp.Table(this=exp.to_identifier(table, quoted=True))
    if qualifier.casefold() != table.casefold():
        source.set("alias", exp.TableAlias(this=exp.to_identifier(qualifier, quoted=True)))
    updated = tree.copy().from_(source)
    updated.set("joins", None)
    updated.set("where", exp.Where(this=exp.EQ(
        this=exp.column(name, table=qualifier, quoted=True), expression=predicate.expression.copy(),
    )))
    return updated


def _add_counted_relation(tree: exp.Select, question: str, schema: SchemaIndex) -> exp.Select | None:
    if not tree.args.get("group") or not any(
        isinstance(item.unalias(), exp.Count) for item in tree.expressions
    ):
        return None
    match = re.search(r"\b(?:how many|(?:the )?number of)\s+([\w ]{3,60}?)(?:\s+(?:are|were|does|do|for|in)\b|[?.])", question.casefold())
    if not match:
        return None
    entity = " ".join(match[1].split()).removeprefix("distinct ").strip()
    aliases = {table.casefold(): qualifier for table, qualifier in resolve_alias_map(tree).values()}
    targets = [original for table, original in schema.tables.items()
               if table not in aliases and table.replace("_", " ").rstrip("s") == entity.rstrip("s")]
    if len(targets) != 1:
        return None
    path = schema.shortest_join_path(list(aliases), targets[0])
    if not path or len(path) > 2:
        return None
    updated = tree.copy()
    for source, source_key, destination, destination_key in path:
        qualifier = aliases[source.casefold()]
        on = exp.EQ(this=exp.column(source_key, table=qualifier, quoted=True),
                    expression=exp.column(destination_key, table=destination, quoted=True))
        updated = updated.join(exp.Table(this=exp.to_identifier(destination, quoted=True)), on=on)
        aliases[destination.casefold()] = destination
    return updated


def _grouped_relation_count(
    tree: exp.Select, question: str, labels: list[str], schema: SchemaIndex,
) -> exp.Select | None:
    match = re.search(
        r"\b(?:how many|(?:the )?number of)\s+([a-z][a-z ]{1,45}?)"
        r"\s+(?:are (?:related|associated|linked) to|belong to) (?:each|every) ([a-z][a-z ]{1,45})",
        question.casefold(),
    )
    if not match or tree.args.get("where") or tree.args.get("having") or tree.args.get("order"):
        return None
    if sum(expected_aggregate(label) == ("count", False, "*") for label in labels) != 1:
        return None
    relations = []
    for phrase in match.groups():
        phrase = phrase.strip().replace(" ", "_")
        table = next((name for name in schema.tables if name.rstrip("s") == phrase.rstrip("s")), None)
        if table is None:
            return None
        relations.append(table)
    counted, grouped = relations
    path = schema.shortest_join_path([grouped], counted)
    if not path:
        return None
    group_columns = []
    projections = []
    for label in labels:
        if expected_aggregate(label) == ("count", False, "*"):
            projections.append(exp.Count(this=exp.Star()))
            continue
        name = schema.table_cols[grouped].get(label.casefold())
        if name is None:
            return None
        column = exp.column(name, table=schema.tables[grouped], quoted=True)
        projections.append(column)
        group_columns.append(column.copy())
    if not group_columns:
        return None
    updated = exp.select(*projections).from_(exp.table_(schema.tables[grouped], quoted=True))
    for parent, parent_column, child, child_column in path:
        predicate = exp.EQ(
            this=exp.column(parent_column, table=parent, quoted=True),
            expression=exp.column(child_column, table=child, quoted=True),
        )
        updated = updated.join(exp.table_(child, quoted=True), on=predicate)
    return updated.group_by(*group_columns)


def _restrict_zero_count_groups(tree: exp.Select, labels: list[str]) -> exp.Select | None:
    if not tree.args.get("group") or not any(expected_aggregate(label) == ("count", False, "*") for label in labels):
        return None
    joins = tree.args.get("joins") or []
    if not any(join.side == "LEFT" for join in joins):
        return None
    updated = tree.copy()
    for join in updated.args["joins"]:
        if join.side == "LEFT":
            join.set("side", None)
            join.set("kind", "INNER")
    return updated


def _exact_quoted_filters(tree: exp.Select, question: str) -> exp.Select | None:
    if re.search(r"\b(?:contains?|containing|starts? with|ends? with|substring|prefix|suffix)\b", question.casefold()):
        return None
    values = {match[1] or match[2] for match in re.finditer(r"'([^']+)'|\"([^\"]+)\"", question)}
    where = tree.args.get("where")
    if not values or where is None:
        return None
    updated = tree.copy()
    changed = False
    for node in list(updated.args["where"].find_all(exp.Like)):
        if not isinstance(node.expression, exp.Literal) or not node.expression.is_string:
            continue
        comparison = node.expression.this.strip("%")
        if comparison not in values or comparison == node.expression.this:
            continue
        if isinstance(node.parent, exp.Not):
            node.parent.replace(exp.NEQ(this=node.this.copy(), expression=exp.Literal.string(comparison)))
        else:
            node.replace(exp.EQ(this=node.this.copy(), expression=exp.Literal.string(comparison)))
        changed = True
    return updated if changed else None


def _complement_filter(tree: exp.Select, question: str) -> exp.Expression | None:
    where = tree.args.get("where")
    if (not re.search(r"\b(?:never|not (?:had|used|visited|played|participated))\b", question.casefold())
            or where is None or tree.args.get("group") or tree.args.get("limit")
            or len(tree.expressions) != 1 or not isinstance(tree.expressions[0].unalias(), exp.Column)):
        return None
    predicate = where.this
    if isinstance(predicate, exp.NEQ) and isinstance(predicate.expression, exp.Literal):
        exclusion = exp.EQ(this=predicate.this.copy(), expression=predicate.expression.copy())
    elif isinstance(predicate, (exp.EQ, exp.Like)) and isinstance(predicate.expression, exp.Literal):
        exclusion = predicate.copy()
        literal = predicate.expression
        if (isinstance(predicate, exp.EQ) and literal.is_string
                and not any(quote + literal.this + quote in question for quote in ("'", '"'))):
            exclusion = exp.EQ(
                this=exp.Lower(this=predicate.this.copy()),
                expression=exp.Literal.string(literal.this.casefold()),
            )
    else:
        parts = _split_and(predicate)
        anti_join = next((part for part in parts if isinstance(part, exp.Not)
                          and isinstance(part.this, exp.Exists)), None)
        if len(parts) != 2 or anti_join is None:
            return None
        criterion = next(part for part in parts if part is not anti_join)
        if not isinstance(criterion, (exp.EQ, exp.Like)) or not isinstance(criterion.expression, exp.Literal):
            return None
        exclusion = exp.and_(criterion.copy(), anti_join.this.copy())
    before = tree.copy()
    after = tree.copy()
    before.set("where", None)
    after.set("where", exp.Where(this=exclusion))
    order = tree.args.get("order")
    for branch in (before, after):
        branch.set("order", None)
        branch.set("distinct", None)
    return exp.Except(this=before, expression=after, distinct=True, order=order.copy() if order else None)


def _rebuild_inner_joins(tree: exp.Select, schema: SchemaIndex) -> exp.Select | None:
    source = tree.args.get("from")
    joins = tree.args.get("joins") or []
    if (len(joins) < 2 or source is None or not isinstance(source.this, exp.Table)
            or tree.find(exp.Subquery) is not None or tree.args.get("with")
            or any(join.side or not isinstance(join.this, exp.Table)
                   or not isinstance(join.args.get("on"), exp.EQ) for join in joins)):
        return None
    tables = [source.this, *(join.this for join in joins)]
    if len({table.name.casefold() for table in tables}) != len(tables):
        return None
    if any(table.name.casefold() not in schema.tables for table in tables):
        return None
    by_name = {table.name.casefold(): table for table in tables}
    identifiers = {
        key: table.name.casefold()
        for table in tables for key in (table.name.casefold(), table.alias_or_name.casefold())
    }
    projection_aliases = {item.alias.casefold() for item in tree.expressions if isinstance(item, exp.Alias)}
    required = set()
    clauses = [
        *tree.expressions,
        *(tree.args[key] for key in ("where", "group", "order", "having") if tree.args.get(key) is not None),
    ]
    for clause in clauses:
        for column in clause.find_all(exp.Column):
            name = column.name.casefold()
            if column.table:
                owners = [identifiers.get(column.table.casefold())]
            elif name in projection_aliases:
                continue
            else:
                owners = [table for table in by_name if name in schema.table_cols[table]]
            if len(owners) != 1 or name not in schema.table_cols.get(owners[0], {}):
                return None
            required.add(owners[0])
    if not required or (len(required) == len(tables) and audit_join_validity(tree, schema) == 0):
        return None
    if any(isinstance(item.unalias(), exp.Star) for item in tree.expressions):
        return None
    if any(isinstance(count.this, exp.Star) for count in tree.find_all(exp.Count)):
        # Joins contribute rows even if COUNT(*) does not name their columns.
        return None
    root = next(table.name.casefold() for table in tables if table.name.casefold() in required)
    updated = tree.copy()
    updated.set("joins", [])
    updated = updated.from_(by_name[root].copy())
    connected = {root: by_name[root].alias_or_name}
    for destination in by_name:
        if destination not in required or destination in connected:
            continue
        path = schema.shortest_join_path(list(connected), destination)
        if not path:
            return None
        for parent, parent_column, child, child_column in path:
            child_key = child.casefold()
            child_table = by_name.get(child_key, exp.Table(this=exp.to_identifier(child, quoted=True)))
            child_alias = child_table.alias_or_name
            predicate = exp.EQ(
                this=exp.column(parent_column, table=connected[parent.casefold()], quoted=True),
                expression=exp.column(child_column, table=child_alias, quoted=True),
            )
            updated = updated.join(child_table.copy(), on=predicate)
            connected[child_key] = child_alias
    return updated


def _ground_aggregate_columns(
    tree: exp.Select, question: str, schema: SchemaIndex,
) -> exp.Select | None:
    """Prefer schema attributes explicitly named in a question over a similar attribute."""
    if tree.find(exp.Subquery) is not None:
        return None
    words = set(re.findall(r"[a-z0-9]+", question.casefold()))
    updated = tree.copy()
    aliases = resolve_alias_map(updated)
    changed = False
    for aggregate in updated.find_all(exp.Avg, exp.Sum, exp.Min, exp.Max):
        column = aggregate.this
        casted = isinstance(column, exp.Cast)
        if casted:
            column = column.this
        if not isinstance(column, exp.Column):
            continue
        name = column.name.casefold()
        if column.table:
            binding = aliases.get(column.table.casefold())
            owners = [binding] if binding is not None else []
        else:
            owners = list(dict.fromkeys(
                binding for binding in aliases.values()
                if name in schema.table_cols.get(binding[0].casefold(), {})
            ))
        if len(owners) != 1:
            continue
        table, qualifier = owners[0]
        table = table.casefold()
        old_tokens = _token_set(name)
        alternatives = []
        for key, physical in schema.table_cols.get(table, {}).items():
            tokens = _token_set(key)
            new_tokens = tokens - old_tokens
            old_specific = old_tokens - tokens
            if (len(tokens & old_tokens) >= 1 and new_tokens and new_tokens <= words
                    and old_specific - words and not old_specific & words
                    and (casted or schema.col_types.get((table, key)) == schema.col_types.get((table, name)))):
                alternatives.append(physical)
        if len(alternatives) == 1:
            column.replace(exp.column(alternatives[0], table=qualifier, quoted=True))
            changed = True
    return updated if changed else None


def _alphabetical_sort_key(
    tree: exp.Select, question: str, schema: SchemaIndex,
) -> list[exp.Select]:
    if not re.search(r"\b(?:alphabetical(?:ly)?|lexicograph\w*)\b", question.casefold()):
        return []
    order = tree.args.get("order")
    if order is None or len(order.expressions) != 1:
        return []
    column = order.expressions[0].this
    if not isinstance(column, exp.Column) or not re.search(r"(?:^|_)id$", column.name.casefold()):
        return []
    aliases = resolve_alias_map(tree)
    alias = aliases.get(column.table.casefold())
    if alias is None and not column.table:
        owners = {entry for entry in aliases.values()
                  if column.name.casefold() in schema.table_cols.get(entry[0].casefold(), {})}
        if len(owners) == 1:
            alias = next(iter(owners))
    if alias is None:
        return []
    table, qualifier = alias
    choices = []
    for origin, target_table, target_id in schema.fk_adj.get(table.casefold(), []):
        if origin.casefold() != column.name.casefold() or target_table.casefold() == table.casefold():
            continue
        for name, physical in schema.table_cols[target_table.casefold()].items():
            if not any(part in schema.col_types.get((target_table.casefold(), name), "")
                       for part in ("TEXT", "CHAR", "CLOB")):
                continue
            if name == "name" or name.endswith(("_name", "_details", "_description")):
                lexical = len(_token_set(name) & set(re.findall(r"[a-z0-9]+", question.casefold())))
                choices.append((-lexical, target_table, target_id, physical))
    variants = []
    for _, target_table, target_id, physical in sorted(set(choices))[:2]:
        updated = tree.copy()
        existing = aliases.get(target_table.casefold())
        target_alias = target_table if existing is None else existing[1]
        if existing is None:
            join = exp.EQ(
                this=exp.column(column.name, table=qualifier, quoted=True),
                expression=exp.column(target_id, table=target_alias, quoted=True),
            )
            updated = updated.join(exp.table_(target_table, quoted=True), on=join)
        updated.args["order"].expressions[0].set("this", exp.column(physical, table=target_alias, quoted=True))
        variants.append(updated)
    return variants


def projection_from_feedback(
    sql: str, example: dict, feedback: dict, ordered: bool, schema: SchemaIndex | None,
) -> str | None:
    """Reuse complete observed rows to verify a projection-only edit after the last check."""
    if not feedback.get("ok") or feedback.get("truncated") or example.get("truncated"):
        return None
    expected_rows = example.get("rows") or []
    observed_rows = feedback.get("rows") or []
    if not expected_rows or len(expected_rows) != len(observed_rows):
        return None
    tree = strip_comments_and_parse(sql)
    if not isinstance(tree, exp.Select) or tree.args.get("distinct"):
        return None
    if any(
        isinstance(item.unalias(), exp.Star) or item.find(exp.Window)
        for item in tree.expressions
    ):
        return None
    for clause_name in ("group", "order"):
        clause = tree.args.get(clause_name)
        if clause is not None and any(
            isinstance(item.this if isinstance(item, exp.Ordered) else item, exp.Literal)
            for item in clause.expressions
        ):
            return None
    labels = example.get("columns") or []
    if not labels or len(labels) >= len(tree.expressions):
        return None
    columns = feedback.get("columns") or []
    if len(columns) != len(tree.expressions):
        return None
    indices = []
    for label in labels:
        matching = [
            i for i, (expr, column) in enumerate(zip(tree.expressions, columns))
            if i not in indices and (projection_agreement(expr, label) == 1.0
                                     or column.casefold() == label.casefold())
        ]
        if len(matching) != 1:
            return None
        indices.append(matching[0])
    if not tree.args.get("group") and any(expr.find(exp.AggFunc) for expr in tree.expressions):
        if not any(tree.expressions[i].find(exp.AggFunc) for i in indices):
            return None
    projected = [tuple(row[i] for i in indices) for row in observed_rows]
    required = [tuple(row) for row in expected_rows]
    if ordered:
        if projected != required:
            return None
    elif Counter(projected) != Counter(required):
        return None
    updated = tree.copy()
    dropped_aliases = {item.alias.casefold(): item.this for idx, item in enumerate(tree.expressions)
                       if idx not in indices and isinstance(item, exp.Alias)}
    for clause in [*(updated.args.get(name) for name in ("group", "where", "having")),
                   *(join.args.get("on") for join in updated.args.get("joins") or [])]:
        if clause is not None and any(
            not column.table and column.name.casefold() in dropped_aliases
            for column in clause.find_all(exp.Column)
        ):
            return None
    order = updated.args.get("order")
    if order is not None:
        for column in list(order.find_all(exp.Column)):
            if not column.table and column.name.casefold() in dropped_aliases:
                column.replace(dropped_aliases[column.name.casefold()].copy())
    updated.set("expressions", [tree.expressions[i].copy() for i in indices])
    return _emit_if_valid(updated, schema)


def semantic_repairs(
    sql: str, question: str, labels: list[str], schema_index: SchemaIndex,
) -> list[tuple[str, str]]:
    tree = strip_comments_and_parse(sql)
    if not isinstance(tree, exp.Select):
        return []
    repairs = [
        ("aggregate_projection", repair_aggregate_projections(tree, labels, schema_index)),
        ("frequency_order", _frequency_order(tree, question)),
        ("count_qualification", _count_qualification(tree, question)),
        ("extend_grouping", _extend_grouping(tree, question, schema_index)),
        ("exact_cardinality", _exact_cardinalities(tree, question)),
        ("direct_entity_lookup", _direct_entity_lookup(tree, question, schema_index)),
        ("add_counted_relation", _add_counted_relation(tree, question, schema_index)),
        ("grouped_relation_count", _grouped_relation_count(tree, question, labels, schema_index)),
        ("inner_join_counts", _restrict_zero_count_groups(tree, labels)),
        ("exact_quoted_filters", _exact_quoted_filters(tree, question)),
        ("complement_filter", _complement_filter(tree, question)),
        ("rebuild_inner_joins", _rebuild_inner_joins(tree, schema_index)),
        ("ground_aggregate_columns", _ground_aggregate_columns(tree, question, schema_index)),
    ]
    repairs.extend(("remove_ungrounded_filter", variant) for variant in _ungrounded_filter_variants(tree, question))
    repairs.extend(("compare_average", variant) for variant in _average_predicates(tree, question, schema_index))
    repairs.extend(("alphabetical_sort_key", variant) for variant in _alphabetical_sort_key(tree, question, schema_index))
    if any(isinstance(expression.unalias(), (exp.Count, exp.Sum, exp.Avg)) for expression in tree.expressions):
        unused = set(_unused_join_indices(tree, schema_index, allow_aggregate=True))
        if unused:
            revised = tree.copy()
            revised.set("joins", [join for idx, join in enumerate(revised.args["joins"]) if idx not in unused])
            repairs.append(("reduce_aggregate_joins", revised))
    results = []
    for tag, variant in repairs:
        if variant is not None:
            emitted = _emit_if_valid(variant, schema_index)
            if emitted:
                results.append((tag, emitted))
    return results


def align_projections_with_example(
    sql: str,
    example: dict,
    schema_index: SchemaIndex | None = None,
) -> list[tuple[str, str]]:
    """Reorder, prune, or add SELECT expressions to match example['columns'] and row types."""
    exp_cols = example.get("columns") or []
    if not exp_cols:
        return []
    tree = strip_comments_and_parse(sql)
    if not isinstance(tree, exp.Select):
        return []
    exprs = list(tree.expressions or [])
    if not exprs or any(isinstance(e, exp.Star) for e in exprs):
        return []

    alias_map = resolve_alias_map(tree)
    k = len(exp_cols)
    ex_rows = example.get("rows") or []
    out: list[tuple[str, str]] = []

    def score_match(expr: exp.Expression, col_idx: int) -> float:
        target = exp_cols[col_idx]
        lbl = _expr_label(expr)
        t_low = target.casefold()
        l_low = lbl.casefold()
        score = 0.0
        if l_low == t_low:
            score += 5.0
        elif _norm_ident(l_low) == _norm_ident(t_low):
            score += 4.2
        elif isinstance(expr.this if isinstance(expr, exp.Alias) else expr, exp.Column):
            cname = (expr.this if isinstance(expr, exp.Alias) else expr).name.casefold()
            if cname == t_low:
                score += 4.5
            elif _norm_ident(cname) == _norm_ident(t_low):
                score += 3.8
        # Aggregate matching e.g. COUNT(*) vs count(*)
        inner = expr.this if isinstance(expr, exp.Alias) else expr
        if isinstance(inner, (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max)):
            raw_sql = inner.sql(dialect="sqlite").casefold().replace(" ", "")
            if raw_sql == t_low.replace(" ", ""):
                score += 5.0
            elif type(inner).__name__.casefold() in t_low:
                score += 2.5
        # Type check with example rows
        ex_t = _infer_col_type_from_example(ex_rows, col_idx)
        ex_e = _infer_expr_type(expr, alias_map, schema_index)
        if ex_t != "unknown" and ex_e != "unknown":
            if ex_t == ex_e:
                score += 0.8
            else:
                score -= 2.5
        score += 0.5 * difflib.SequenceMatcher(None, l_low, t_low).ratio()
        return score

    # Case 1: Exact same length -> check if reordering improves match
    if len(exprs) == k and k > 1:
        # Greedy or small backtracking assignment for k <= 6
        best_perm = list(range(k))
        best_score = sum(score_match(exprs[i], i) for i in range(k))
        if k <= 6:
            from itertools import permutations
            for perm in permutations(range(k)):
                sc = sum(score_match(exprs[perm[i]], i) for i in range(k))
                if sc > best_score + 0.4:
                    best_score = sc
                    best_perm = list(perm)
        if best_perm != list(range(k)):
            mod = tree.copy()
            mod.set("expressions", [exprs[i].copy() for i in best_perm])
            s = _emit_if_valid(mod, schema_index)
            if s:
                out.append(("align_projection_order", s))

    # Case 2: Too many projections -> keep best K matching expressions
    if len(exprs) > k and k <= 6:
        used_idx = set()
        chosen = []
        ok = True
        for c_idx in range(k):
            candidates = [(score_match(exprs[i], c_idx), i) for i in range(len(exprs)) if i not in used_idx]
            if not candidates:
                ok = False
                break
            sc, best_i = max(candidates)
            if sc < 0.8:
                ok = False
            used_idx.add(best_i)
            chosen.append(exprs[best_i].copy())
        if ok and len(chosen) == k:
            mod = tree.copy()
            # Substitute dropped projection aliases referenced in ORDER BY or HAVING
            dropped_aliases = {}
            for idx, e in enumerate(exprs):
                if idx not in used_idx and isinstance(e, exp.Alias):
                    dropped_aliases[e.alias.casefold()] = e.this
            if dropped_aliases:
                for clause_key in ("order", "having"):
                    clause = mod.args.get(clause_key)
                    if clause is not None:
                        for col in list(clause.find_all(exp.Column)):
                            if not col.table and col.name.casefold() in dropped_aliases:
                                col.replace(dropped_aliases[col.name.casefold()].copy())
            mod.set("expressions", chosen)
            s = _emit_if_valid(mod, schema_index)
            if s:
                out.append(("align_prune_projections", s))

    # Case 2b: Same length, but a projection mismatches example["columns"][i] -> synthesize replacement
    if len(exprs) == k and schema_index is not None:
        mod_rep = tree.copy()
        replaced_any = False
        for i in range(k):
            if score_match(exprs[i], i) < 2.2:
                syn = _synthesize_projection(exp_cols[i], tree, alias_map, schema_index)
                if syn is not None and syn.sql(dialect="sqlite").casefold() != exprs[i].sql(dialect="sqlite").casefold():
                    mod_rep.expressions[i] = syn
                    replaced_any = True
        if replaced_any:
            s = _emit_if_valid(mod_rep, schema_index)
            if s:
                out.append(("align_replace_projection", s))

    # Case 3: Too few projections -> add missing slot(s) from example["columns"]
    if len(exprs) < k and k - len(exprs) <= 2:
        # Match existing exprs to slots
        remaining_slots = list(range(k))
        slot_to_expr: dict[int, exp.Expression] = {}
        for e in exprs:
            best_s = max(remaining_slots, key=lambda idx: score_match(e, idx))
            slot_to_expr[best_s] = e.copy()
            remaining_slots.remove(best_s)
        synth_ok = True
        for idx in remaining_slots:
            syn = _synthesize_projection(exp_cols[idx], tree, alias_map, schema_index)
            if syn is None:
                synth_ok = False
                break
            slot_to_expr[idx] = syn
        if synth_ok and len(slot_to_expr) == k:
            mod = tree.copy()
            mod.set("expressions", [slot_to_expr[i] for i in range(k)])
            # If we added an aggregate and there was no GROUP BY while non-agg cols exist, don't force broken SQL;
            # SQLite check will verify if valid, or we can add GROUP BY on non-agg cols too!
            s = _emit_if_valid(mod, schema_index)
            if s:
                out.append(("align_add_projection", s))

    return out


def repair_schema_errors(sql: str, error: dict | None, schema_index: SchemaIndex | None) -> list[tuple[str, str]]:
    """Fix no-such-column, ambiguous-column, and no-such-table errors using schema FK graph."""
    if not error or not schema_index:
        return []
    msg = error.get("message") or ""
    low = msg.casefold()
    tree = strip_comments_and_parse(sql)
    if not isinstance(tree, exp.Select):
        return []
    out: list[tuple[str, str]] = []
    alias_map = resolve_alias_map(tree)
    present_tables = [rt for rt, _ in alias_map.values()]

    # 1. Ambiguous column name: X
    if "ambiguous column name:" in low:
        col_raw = msg.split(":", 1)[1].strip().split(".")[-1].strip()
        owners = [(rt, qual, schema_index.match_column_in_table(rt, col_raw)) for rt, qual in alias_map.values()]
        owners = [(rt, qual, mc) for rt, qual, mc in owners if mc]
        for _, qual, mc in owners[:2]:
            mod = tree.copy()
            changed = False
            for col in mod.find_all(exp.Column):
                if not col.table and col.name.casefold() == col_raw.casefold():
                    col.set("table", exp.to_identifier(qual))
                    col.set("this", exp.to_identifier(mc))
                    changed = True
            if changed:
                s = _emit_if_valid(mod, schema_index)
                if s:
                    out.append(("disambiguate_column", s))

    # 2. No such column: [T.]C
    if "no such column:" in low:
        raw_ref = msg.split(":", 1)[1].strip()
        if "." in raw_ref:
            raw_tbl, raw_col = raw_ref.split(".", 1)
        else:
            raw_tbl, raw_col = "", raw_ref

        # 2a. Check if column exists in one of the already-present tables (fuzzy or wrong qualifier)
        for rt, qual in alias_map.values():
            mc = schema_index.match_column_in_table(rt, raw_col)
            if mc:
                mod = tree.copy()
                changed = False
                for col in mod.find_all(exp.Column):
                    same_col = col.name.casefold() == raw_col.casefold()
                    same_tbl = (not raw_tbl) or ((col.table or "").casefold() == raw_tbl.casefold())
                    if same_col and same_tbl:
                        col.set("table", exp.to_identifier(qual))
                        col.set("this", exp.to_identifier(mc))
                        changed = True
                if changed:
                    s = _emit_if_valid(mod, schema_index)
                    if s:
                        out.append(("rebind_column_to_present_table", s))

        # 2b. Column lives on another schema table -> find shortest FK path and splice JOIN
        candidates = schema_index.find_tables_with_column(raw_col)
        for tgt_tbl, tgt_col in candidates[:3]:
            if tgt_tbl.casefold() in {t.casefold() for t in present_tables}:
                continue
            path = schema_index.shortest_join_path(present_tables, tgt_tbl)
            if not path:
                continue
            mod = tree.copy()
            mod_alias_map = resolve_alias_map(mod)
            for from_t, from_c, to_t, to_c in path:
                from_qual = mod_alias_map.get(from_t.casefold(), (from_t, from_t))[1]
                to_qual = to_t
                if to_t.casefold() not in mod_alias_map:
                    join_node = exp.Join(
                        this=exp.Table(this=exp.to_identifier(to_t)),
                        on=exp.EQ(
                            this=exp.Column(this=exp.to_identifier(from_c), table=exp.to_identifier(from_qual)),
                            expression=exp.Column(this=exp.to_identifier(to_c), table=exp.to_identifier(to_qual)),
                        ),
                    )
                    mod.append("joins", join_node)
                    mod_alias_map[to_t.casefold()] = (to_t, to_qual)
            changed = False
            for col in mod.find_all(exp.Column):
                same_col = col.name.casefold() == raw_col.casefold()
                same_tbl = (not raw_tbl) or ((col.table or "").casefold() == raw_tbl.casefold())
                if same_col and same_tbl:
                    col.set("table", exp.to_identifier(tgt_tbl))
                    col.set("this", exp.to_identifier(tgt_col))
                    changed = True
            if changed:
                s = _emit_if_valid(mod, schema_index)
                if s:
                    out.append(("fk_join_missing_column", s))

    # 3. No such table: T
    if "no such table:" in low:
        raw_tbl = msg.split(":", 1)[1].strip()
        mt = schema_index.match_table(raw_tbl)
        if mt:
            mod = tree.copy()
            changed = False
            for tbl in mod.find_all(exp.Table):
                if (tbl.name or "").casefold() == raw_tbl.casefold():
                    tbl.set("this", exp.to_identifier(mt))
                    changed = True
            if changed:
                s = _emit_if_valid(mod, schema_index)
                if s:
                    out.append(("fix_table_name", s))

    return out


def _collect_table_refs_outside_joins(select_node: exp.Select) -> dict[str, int]:
    """Count references to each alias/table outside Join.on clauses."""
    counts: dict[str, int] = {}
    clone = select_node.copy()
    for j in clone.args.get("joins") or []:
        j.set("on", None)
    for col in clone.find_all(exp.Column):
        if col.table:
            k = col.table.casefold()
            counts[k] = counts.get(k, 0) + 1
    return counts


def _unused_join_indices(
    select_node: exp.Select, schema_index: SchemaIndex | None, *, allow_aggregate: bool = False,
) -> list[int]:
    joins = list(select_node.args.get("joins") or [])
    if not joins:
        return []
    # With aggregates the reduced join is a distinct hypothesis requiring a check.
    if not allow_aggregate:
        if select_node.args.get("group") is not None or select_node.args.get("having") is not None:
            return []
        if any(isinstance(n, (exp.Count, exp.Sum, exp.Avg)) for e in select_node.expressions for n in e.walk()):
            return []
    # Never prune if SELECT has * or unqualified columns when >1 table exists
    if any(isinstance(e, exp.Star) for e in select_node.expressions or []):
        return []
    clone = select_node.copy()
    for j in clone.args.get("joins") or []:
        j.set("on", None)
    unqualified_cols = [c.name.casefold() for c in clone.find_all(exp.Column) if not c.table]
    ext_refs = _collect_table_refs_outside_joins(select_node)

    unused = []
    for idx, j in enumerate(joins):
        if not isinstance(j.this, exp.Table):
            continue
        tname = j.this.name
        alias = j.this.alias or tname
        keys = {tname.casefold(), alias.casefold()}
        if any(ext_refs.get(k, 0) > 0 for k in keys):
            continue
        # Also make sure no unqualified column outside ON belongs to this joined table
        if schema_index and unqualified_cols:
            tcols = schema_index.table_cols.get(tname.casefold(), {})
            if any(uc in tcols for uc in unqualified_cols):
                continue
        elif unqualified_cols:
            continue
        # Also ensure no later join depends solely on this table
        later_refs = set()
        for j2 in joins[idx + 1:]:
            if j2.args.get("on"):
                for c in j2.args["on"].find_all(exp.Column):
                    if c.table:
                        later_refs.add(c.table.casefold())
        if keys & later_refs:
            continue
        unused.append(idx)
    return unused


def generate_structural_repairs(
    sql: str,
    question: str,
    example: dict,
    ordered: bool,
    schema_index: SchemaIndex | None = None,
    pub_feedback: dict | None = None,
) -> list[tuple[str, str]]:
    """Generate principled structural repairs & multi-instance generalization cleaners."""
    tree = strip_comments_and_parse(sql)
    if tree is None:
        return []
    cues = question_cues(question)
    out: list[tuple[str, str]] = []

    if isinstance(tree, exp.Select):
        alias_map = resolve_alias_map(tree)
        joins = list(tree.args.get("joins") or [])

        # A. Toggle DISTINCT
        has_distinct = tree.args.get("distinct") is not None
        if has_distinct:
            mod = tree.copy()
            mod.set("distinct", None)
            s = _emit_if_valid(mod, schema_index)
            if s:
                out.append(("remove_distinct", s))
        else:
            mod = tree.copy()
            mod.set("distinct", exp.Distinct())
            s = _emit_if_valid(mod, schema_index)
            if s:
                out.append(("add_distinct", s))

        # B. COUNT(DISTINCT x) -> COUNT(*)
        mod_cd = tree.copy()
        changed_cd = False
        for cnt in mod_cd.find_all(exp.Count):
            if isinstance(cnt.this, exp.Distinct):
                cnt.set("this", exp.Star())
                changed_cd = True
        if changed_cd:
            s = _emit_if_valid(mod_cd, schema_index)
            if s:
                out.append(("count_distinct_to_star", s))

        # C. Remove unrequested IS NOT NULL from WHERE
        where_node = tree.args.get("where")
        if where_node is not None and not cues["wants_not_null"]:
            mod_nn = tree.copy()
            w = mod_nn.args.get("where")
            removed_nn = False

            def _strip_not_null(expr: exp.Expression) -> exp.Expression | None:
                nonlocal removed_nn
                if isinstance(expr, exp.Not) and isinstance(expr.this, exp.Is) and isinstance(expr.this.expression, exp.Null):
                    removed_nn = True
                    return None
                if isinstance(expr, exp.And):
                    left = _strip_not_null(expr.this)
                    right = _strip_not_null(expr.expression)
                    if left is None:
                        return right
                    if right is None:
                        return left
                    return exp.And(this=left, expression=right)
                return expr

            new_w = _strip_not_null(w.this)
            if removed_nn:
                if new_w is None:
                    mod_nn.set("where", None)
                else:
                    mod_nn.set("where", exp.Where(this=new_w))
                s = _emit_if_valid(mod_nn, schema_index)
                if s:
                    out.append(("remove_is_not_null", s))

        # D. Prune unused JOINs
        unused_idxs = _unused_join_indices(tree, schema_index)
        if unused_idxs:
            # Prune all unused joins at once, and also single unused joins
            mod_j = tree.copy()
            kept = [j.copy() for i, j in enumerate(joins) if i not in set(unused_idxs)]
            mod_j.set("joins", kept)
            s = _emit_if_valid(mod_j, schema_index)
            if s:
                out.append(("prune_unused_joins", s))
            # Also try converting single unused inner JOIN to WHERE pk IN (SELECT fk FROM joined)
            if len(unused_idxs) == 1 and len(joins) == 1:
                j0 = joins[0]
                on_expr = j0.args.get("on")
                if isinstance(on_expr, exp.EQ) and isinstance(on_expr.this, exp.Column) and isinstance(on_expr.expression, exp.Column):
                    j_tbl = j0.this
                    j_keys = {j_tbl.name.casefold(), (j_tbl.alias or j_tbl.name).casefold()}
                    c1, c2 = on_expr.this, on_expr.expression
                    if (c1.table or "").casefold() in j_keys:
                        inner_col, outer_col = c1, c2
                    else:
                        inner_col, outer_col = c2, c1
                    sub = exp.select(exp.Column(this=exp.to_identifier(inner_col.name))).from_(exp.Table(this=exp.to_identifier(j_tbl.name)))
                    mod_in = tree.copy()
                    mod_in.set("joins", [])
                    in_pred = exp.In(this=outer_col.copy(), query=exp.Subquery(this=sub))
                    old_w = mod_in.args.get("where")
                    if old_w is not None:
                        mod_in.set("where", exp.Where(this=exp.And(this=old_w.this.copy(), expression=in_pred)))
                    else:
                        mod_in.set("where", exp.Where(this=in_pred))
                    s2 = _emit_if_valid(mod_in, schema_index)
                    if s2:
                        out.append(("join_to_in_subquery", s2))

        # E. Anti-duplication AVG/SUM over JOIN -> IN (SELECT ...)
        has_avg_sum = any(isinstance(n, (exp.Avg, exp.Sum)) for n in tree.expressions or [])
        if has_avg_sum and len(joins) == 1 and not tree.args.get("group"):
            j0 = joins[0]
            if isinstance(j0.this, exp.Table):
                j_keys = {j0.this.name.casefold(), (j0.this.alias or j0.this.name).casefold()}
                sel_refs = {c.table.casefold() for e in (tree.expressions or []) for c in e.find_all(exp.Column) if c.table}
                if not (j_keys & sel_refs):
                    on_expr = j0.args.get("on")
                    if isinstance(on_expr, exp.EQ) and isinstance(on_expr.this, exp.Column) and isinstance(on_expr.expression, exp.Column):
                        c1, c2 = on_expr.this, on_expr.expression
                        if (c1.table or "").casefold() in j_keys:
                            inner_col, outer_col = c1, c2
                        else:
                            inner_col, outer_col = c2, c1
                        # Move WHERE predicates referencing j_keys into subquery
                        sub_preds = []
                        outer_preds = []
                        if where_node is not None:
                            parts = _split_and(where_node.this)
                            for p in parts:
                                p_refs = {c.table.casefold() for c in p.find_all(exp.Column) if c.table}
                                if p_refs and p_refs <= j_keys:
                                    sub_preds.append(p.copy())
                                else:
                                    outer_preds.append(p.copy())
                        sub = exp.select(inner_col.copy()).from_(j0.this.copy())
                        if sub_preds:
                            sub = sub.where(_join_and(sub_preds))
                        in_pred = exp.In(this=outer_col.copy(), query=exp.Subquery(this=sub))
                        outer_preds.append(in_pred)
                        mod_semi = tree.copy()
                        mod_semi.set("joins", [])
                        mod_semi.set("where", exp.Where(this=_join_and(outer_preds)))
                        s = _emit_if_valid(mod_semi, schema_index)
                        if s:
                            out.append(("avg_join_to_semijoin", s))

        # F. Same-name column table swap (e.g. photos.name -> camera_lens.name)
        if schema_index and len(alias_map) > 1:
            for e_idx, proj in enumerate(tree.expressions or []):
                inner = proj.this if isinstance(proj, exp.Alias) else proj
                if isinstance(inner, exp.Column) and inner.table:
                    cname = inner.name
                    cur_qual = inner.table.casefold()
                    for _, (rt, qual) in alias_map.items():
                        if qual.casefold() == cur_qual:
                            continue
                        mc = schema_index.match_column_in_table(rt, cname)
                        if mc:
                            mod_sw = tree.copy()
                            new_col = exp.Column(this=exp.to_identifier(mc), table=exp.to_identifier(qual))
                            if isinstance(mod_sw.expressions[e_idx], exp.Alias):
                                mod_sw.expressions[e_idx].set("this", new_col)
                            else:
                                mod_sw.expressions[e_idx] = new_col
                            s = _emit_if_valid(mod_sw, schema_index)
                            if s:
                                out.append(("swap_same_name_col_table", s))

        # G. Set-operation repairs: INTERSECT for "both", EXCEPT for negation with !=
        if cues["wants_both"] and where_node is not None:
            for node in where_node.find_all(exp.In, exp.Or):
                if isinstance(node, exp.In) and len(node.expressions or []) == 2 and not node.args.get("query"):
                    col = node.this
                    v1, v2 = node.expressions[0], node.expressions[1]
                    b1, b2 = tree.copy(), tree.copy()
                    b1.set("distinct", None)
                    b2.set("distinct", None)
                    b1.set("where", exp.Where(this=exp.EQ(this=col.copy(), expression=v1.copy())))
                    b2.set("where", exp.Where(this=exp.EQ(this=col.copy(), expression=v2.copy())))
                    for branch in (b1, b2):
                        u_idx = set(_unused_join_indices(branch, schema_index))
                        if u_idx:
                            branch.set("joins", [j.copy() for i, j in enumerate(branch.args.get("joins") or []) if i not in u_idx])
                    inter = exp.Intersect(this=b1, expression=b2, distinct=True)
                    s = _emit_if_valid(inter, schema_index)
                    if s:
                        out.append(("in_to_intersect", s))
                    break
                if isinstance(node, exp.Or) and isinstance(node.this, exp.EQ) and isinstance(node.expression, exp.EQ):
                    if node.this.this.sql(dialect="sqlite") == node.expression.this.sql(dialect="sqlite"):
                        b1, b2 = tree.copy(), tree.copy()
                        b1.set("distinct", None)
                        b2.set("distinct", None)
                        b1.set("where", exp.Where(this=node.this.copy()))
                        b2.set("where", exp.Where(this=node.expression.copy()))
                        for branch in (b1, b2):
                            u_idx = set(_unused_join_indices(branch, schema_index))
                            if u_idx:
                                branch.set("joins", [j.copy() for i, j in enumerate(branch.args.get("joins") or []) if i not in u_idx])
                        inter = exp.Intersect(this=b1, expression=b2, distinct=True)
                        s = _emit_if_valid(inter, schema_index)
                        if s:
                            out.append(("in_to_intersect", s))
                        break

        if cues["wants_negation"] and where_node is not None and joins:
            for neg_node in where_node.find_all(exp.NEQ, exp.Not):
                target_col = None
                replacement_pred = None
                if isinstance(neg_node, exp.NEQ) and isinstance(neg_node.this, exp.Column):
                    target_col = neg_node.this
                    replacement_pred = exp.EQ(this=neg_node.this.copy(), expression=neg_node.expression.copy())
                elif isinstance(neg_node, exp.Not) and isinstance(neg_node.this, exp.In) and isinstance(neg_node.this.this, exp.Column):
                    target_col = neg_node.this.this
                    replacement_pred = neg_node.this.copy()
                if target_col is None:
                    continue
                b_all = tree.copy()
                b_all.set("distinct", None)
                neg_tbl = target_col.table.casefold() if target_col.table else ""
                kept_joins = [
                    j.copy()
                    for j in joins
                    if not (
                        isinstance(j.this, exp.Table)
                        and (j.this.name.casefold() == neg_tbl or (j.this.alias or "").casefold() == neg_tbl)
                    )
                ]
                if len(kept_joins) < len(joins):
                    b_all.set("joins", kept_joins)
                    b_all.set("where", None)
                    u_idx = set(_unused_join_indices(b_all, schema_index))
                    if u_idx:
                        b_all.set("joins", [j.copy() for i, j in enumerate(kept_joins) if i not in u_idx])
                    b_exc = tree.copy()
                    b_exc.set("distinct", None)
                    # Convert LEFT JOIN to INNER JOIN in the excluded branch
                    for jb in b_exc.args.get("joins") or []:
                        jb.set("side", None)
                    for node in b_exc.find_all(type(neg_node)):
                        if node.sql(dialect="sqlite") == neg_node.sql(dialect="sqlite"):
                            node.replace(replacement_pred)
                            break
                    exc = exp.Except(this=b_all, expression=b_exc, distinct=True)
                    s = _emit_if_valid(exc, schema_index)
                    if s:
                        out.append(("neq_join_to_except", s))
                    break

        # H. Superlative missing GROUP BY SUM(...) (e.g. SELECT Year FROM degrees ORDER BY Degrees DESC LIMIT 1)
        if tree.args.get("limit") is not None and not tree.args.get("group") and tree.args.get("order"):
            order = tree.args["order"]
            if len(order.expressions or []) == 1 and len(tree.expressions or []) == 1:
                ord_item = order.expressions[0]
                if isinstance(ord_item.this, exp.Column) and isinstance(tree.expressions[0], exp.Column):
                    sel_col = tree.expressions[0]
                    ord_col = ord_item.this
                    if sel_col.name.casefold() != ord_col.name.casefold():
                        mod_gb = tree.copy()
                        mod_gb.set("group", exp.Group(expressions=[sel_col.copy()]))
                        new_ord = exp.Ordered(this=exp.Sum(this=ord_col.copy()), desc=ord_item.args.get("desc", False))
                        mod_gb.set("order", exp.Order(expressions=[new_ord]))
                        s = _emit_if_valid(mod_gb, schema_index)
                        if s:
                            out.append(("add_groupby_sum_order", s))

        # I. Ordering flip (ASC <-> DESC) when ordered=True
        if ordered and tree.args.get("order"):
            mod_ord = tree.copy()
            ord_exprs = mod_ord.args["order"].expressions
            if ord_exprs:
                first_ord = ord_exprs[0]
                first_ord.set("desc", not bool(first_ord.args.get("desc", False)))
                s = _emit_if_valid(mod_ord, schema_index)
                if s:
                    out.append(("flip_order_direction", s))

        # J. De-correlate inequality subquery missing MAX/MIN
        if where_node is not None:
            mod_sub = tree.copy()
            changed_sub = False
            q_low_sub = " " + (question or "").casefold() + " "
            is_any_cue = (" any " in q_low_sub) and (" all " not in q_low_sub) and (" every " not in q_low_sub)
            for cmp_node in mod_sub.args["where"].find_all(exp.GT, exp.GTE, exp.LT, exp.LTE):
                rhs = cmp_node.expression
                if isinstance(rhs, exp.Subquery) and isinstance(rhs.this, exp.Select):
                    sub_sel = rhs.this
                    if sub_sel.expressions and len(sub_sel.expressions) == 1:
                        proj = sub_sel.expressions[0]
                        inner_proj = proj.this if isinstance(proj, exp.Alias) else proj
                        if isinstance(inner_proj, exp.Column) and not isinstance(inner_proj, (exp.Max, exp.Min, exp.Avg, exp.Sum, exp.Count)):
                            if is_any_cue:
                                agg = exp.Min(this=inner_proj.copy()) if isinstance(cmp_node, (exp.GT, exp.GTE)) else exp.Max(this=inner_proj.copy())
                            else:
                                agg = exp.Max(this=inner_proj.copy()) if isinstance(cmp_node, (exp.GT, exp.GTE)) else exp.Min(this=inner_proj.copy())
                            sub_sel.set("expressions", [agg])
                            # Remove accidental outer alias reference inside inner WHERE if table matches inner FROM
                            sub_from = sub_sel.args.get("from")
                            if sub_from and isinstance(sub_from.this, exp.Table):
                                sub_tbl = sub_from.this.name.casefold()
                                sub_qual = (sub_from.this.alias or sub_from.this.name)
                                for c in sub_sel.find_all(exp.Column):
                                    if c.table and c.table.casefold() not in {sub_qual.casefold(), sub_tbl}:
                                        if schema_index and schema_index.match_column_in_table(sub_from.this.name, c.name):
                                            c.set("table", None)
                            changed_sub = True
            if changed_sub:
                s = _emit_if_valid(mod_sub, schema_index)
                if s:
                    out.append(("decorrelate_subquery_agg", s))

        # K. Case-insensitive string equality (LOWER(col) = LOWER('val'))
        if where_node is not None:
            mod_ci = tree.copy()
            changed_ci = False
            for eq in list(mod_ci.args["where"].find_all(exp.EQ)):
                if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Literal) and eq.expression.is_string:
                    val = eq.expression.this
                    if any(ch.isalpha() for ch in val):
                        eq.set("this", exp.Lower(this=eq.this.copy()))
                        eq.set("expression", exp.Literal.string(val.lower()))
                        changed_ci = True
            if changed_ci:
                s = _emit_if_valid(mod_ci, schema_index)
                if s:
                    out.append(("case_insensitive_eq", s))

    return out


def _split_and(node: exp.Expression) -> list[exp.Expression]:
    if isinstance(node, exp.And):
        return _split_and(node.this) + _split_and(node.expression)
    return [node]


def _join_and(parts: list[exp.Expression]) -> exp.Expression:
    cur = parts[0]
    for p in parts[1:]:
        cur = exp.And(this=cur, expression=p)
    return cur


def extract_filter_targets(sql: str, schema_index: SchemaIndex | None) -> list[tuple[str, str, str]]:
    """Return list of (table_name, col_name, literal_str) from equality/IN/LIKE WHERE filters."""
    if not schema_index:
        return []
    tree = strip_comments_and_parse(sql)
    if not isinstance(tree, exp.Select):
        return []
    alias_map = resolve_alias_map(tree)
    where_node = tree.args.get("where")
    if where_node is None:
        return []
    targets: list[tuple[str, str, str]] = []
    for node in where_node.find_all(exp.EQ, exp.NEQ, exp.Is, exp.Not):
        col = None
        lit_val = ""
        if isinstance(node, (exp.EQ, exp.NEQ)) and isinstance(node.this, exp.Column):
            col = node.this
            if isinstance(node.expression, exp.Literal):
                lit_val = str(node.expression.this)
        elif isinstance(node, exp.Is) and isinstance(node.this, exp.Column):
            col = node.this
            lit_val = "NULL"
        if col is None:
            continue
        t_key = (col.table or "").casefold()
        real_tbl = alias_map[t_key][0] if t_key in alias_map else None
        if real_tbl is None:
            matches = [rt for rt, _ in alias_map.values() if schema_index.match_column_in_table(rt, col.name)]
            if len(matches) == 1:
                real_tbl = matches[0]
        if real_tbl:
            mc = schema_index.match_column_in_table(real_tbl, col.name)
            if mc:
                targets.append((real_tbl, mc, lit_val))
    return targets


def apply_probe_values(
    sql: str,
    table_name: str,
    col_name: str,
    observed_values: list,
    question: str,
    schema_index: SchemaIndex | None,
) -> list[tuple[str, str]]:
    """Rewrite WHERE filters on (table_name, col_name) using probed distinct DB values."""
    if not observed_values:
        return []
    tree = strip_comments_and_parse(sql)
    if not isinstance(tree, exp.Select):
        return []
    alias_map = resolve_alias_map(tree)
    where_node = tree.args.get("where")
    if where_node is None:
        return []

    q_low = (question or "").casefold()
    str_vals = [v for v in observed_values if isinstance(v, str)]
    num_vals = [v for v in observed_values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    out: list[tuple[str, str]] = []

    def _matches_target(col: exp.Column) -> bool:
        if _norm_ident(col.name) != _norm_ident(col_name):
            return False
        if not col.table:
            return True
        rt = alias_map.get(col.table.casefold(), (col.table, col.table))[0]
        return rt.casefold() == table_name.casefold()

    def _pick_replacement_values(old_lit: str) -> list:
        cands = []
        old_clean = old_lit.strip().casefold()
        # 1. Exact case-insensitive or whitespace-trimmed match in str_vals
        for v in str_vals:
            if v.strip().casefold() == old_clean and v != old_lit:
                cands.append(v)
        # 2. Multi-word phrase / capitalized entity match from question
        if not cands and str_vals:
            for v in str_vals:
                vl = v.strip().casefold()
                if len(vl) >= 3 and vl in q_low and v != old_lit:
                    cands.append(v)
        # Test the full minute bucket when the stored value includes seconds.
        if old_clean.isdigit() and re.search(rf"\b{re.escape(old_clean)}\s+minutes?\b", q_low):
            if any(re.match(rf"^0?{re.escape(old_clean)}:\d{{2}}", v.strip()) for v in str_vals):
                prefixes = [prefix for prefix in (old_clean, old_clean.zfill(2))
                            if any(v.startswith(prefix + ":") for v in str_vals)]
                if len(set(prefixes)) == 1:
                    cands.insert(0, f"__LIKE__:{prefixes[0]}:%")
        # 3. Substring / unit-prefix / fuzzy match against str_vals.
        if not cands and str_vals:
            for v in str_vals:
                vc = v.strip().casefold()
                if old_clean and (old_clean in vc or vc in old_clean):
                    cands.append(v)
        if not cands and str_vals and old_clean.isdigit():
            # E.g. '4' against '4:12', '4:35' -> LIKE '4:%'
            if any(re.match(rf"^{re.escape(old_clean)}[:\s]", v.strip()) for v in str_vals):
                cands.append(f"__LIKE__:{old_clean}:%")
        if not cands and str_vals:
            close = difflib.get_close_matches(old_lit, str_vals, n=2, cutoff=0.6)
            cands.extend(close)
        # 4. Boolean / binary encoding (e.g. 0/1 vs 'Yes'/'No' vs 'T'/'F' vs 'logged_in')
        if set(num_vals) <= {0, 1} and num_vals:
            if any(w in q_low for w in ("not ", "never", "without", "inactive", "no ", "false", "offline")):
                cands.extend([0, 1])
            else:
                cands.extend([1, 0])
        elif {v.strip().casefold() for v in str_vals} <= {"yes", "no", "y", "n", "t", "f", "true", "false"}:
            neg = any(w in q_low for w in ("not ", "never", "without", "no ", "false"))
            for v in str_vals:
                vl = v.strip().casefold()
                if neg and vl in ("no", "n", "f", "false"):
                    cands.insert(0, v)
                elif not neg and vl in ("yes", "y", "t", "true"):
                    cands.insert(0, v)
        return list(dict.fromkeys(cands))[:3]

    for pred in list(where_node.find_all(exp.EQ, exp.Is, exp.Not)):
        col = None
        old_lit = ""
        if isinstance(pred, exp.EQ) and isinstance(pred.this, exp.Column):
            col = pred.this
            if isinstance(pred.expression, exp.Literal):
                old_lit = str(pred.expression.this)
        elif isinstance(pred, exp.Not) and isinstance(pred.this, exp.Is) and isinstance(pred.this.this, exp.Column):
            col = pred.this.this
            old_lit = "NOT_NULL"
        if col is None or not _matches_target(col):
            continue

        for val in _pick_replacement_values(old_lit):
            mod = tree.copy()
            replaced = False
            for p2 in mod.args["where"].find_all(exp.EQ, exp.Not):
                if p2.sql(dialect="sqlite") == pred.sql(dialect="sqlite"):
                    if isinstance(val, str) and val.startswith("__LIKE__:"):
                        pat = val[len("__LIKE__:"):]
                        p2.replace(exp.Like(this=col.copy(), expression=exp.Literal.string(pat)))
                    else:
                        new_lit = exp.Literal.string(val) if isinstance(val, str) else exp.Literal.number(val)
                        p2.replace(exp.EQ(this=col.copy(), expression=new_lit))
                    replaced = True
                    break
            if replaced:
                s = _emit_if_valid(mod, schema_index)
                if s:
                    out.append(("probe_value_rewrite", s))

    return out


def _is_valid_fk_edge(t1: str, c1: str, t2: str, c2: str, schema_index: SchemaIndex) -> bool:
    t1l, t2l = t1.casefold(), t2.casefold()
    c1l, c2l = c1.casefold(), c2.casefold()
    for from_col, dst_t, to_col in schema_index.fk_adj.get(t1l, []):
        if dst_t.casefold() == t2l and from_col.casefold() == c1l and to_col.casefold() == c2l:
            return True
    if _norm_ident(c1) == _norm_ident(c2):
        return True
    return False


def audit_join_validity(tree: exp.Expression | None, schema_index: SchemaIndex | None) -> int:
    """Count JOIN ON equality pairs that violate schema FK edges, have mismatched columns, or self-join identically."""
    if not isinstance(tree, exp.Select) or not schema_index:
        return 0
    alias_map = resolve_alias_map(tree)
    bad = 0
    for j in tree.args.get("joins") or []:
        on_expr = j.args.get("on")
        if not isinstance(on_expr, exp.EQ):
            continue
        if isinstance(on_expr.this, exp.Column) and isinstance(on_expr.expression, exp.Column):
            c1, c2 = on_expr.this, on_expr.expression
            q1 = (c1.table or "").casefold()
            q2 = (c2.table or "").casefold()
            t1 = alias_map.get(q1, (c1.table or "", ""))[0]
            t2 = alias_map.get(q2, (c2.table or "", ""))[0]
            if q1 and q1 == q2:
                bad += 1
            elif t1 and t2 and t1.casefold() != t2.casefold():
                if not _is_valid_fk_edge(t1, c1.name, t2, c2.name, schema_index):
                    bad += 1
    return bad


def repair_invalid_joins(sql: str, schema_index: SchemaIndex | None) -> list[tuple[str, str]]:
    """Replace non-FK mismatched JOINs with shortest schema FK path."""
    if not schema_index:
        return []
    tree = strip_comments_and_parse(sql)
    if not isinstance(tree, exp.Select):
        return []
    if audit_join_validity(tree, schema_index) == 0:
        return []
    alias_map = resolve_alias_map(tree)
    from_clause = tree.args.get("from")
    if not from_clause or not isinstance(from_clause.this, exp.Table):
        return []
    base_tbl = from_clause.this.name
    joins = list(tree.args.get("joins") or [])
    if len(joins) != 1 or not isinstance(joins[0].this, exp.Table):
        return []
    tgt_tbl = joins[0].this.name
    tgt_alias = joins[0].this.alias or tgt_tbl
    path = schema_index.shortest_join_path([base_tbl], tgt_tbl)
    if not path:
        return []
    mod = tree.copy()
    new_joins = []
    cur_alias_map = {base_tbl.casefold(): from_clause.this.alias or base_tbl}
    for idx, (ft, fc, tt, tc) in enumerate(path):
        f_qual = cur_alias_map.get(ft.casefold(), ft)
        t_qual = tgt_alias if (idx == len(path) - 1 and tt.casefold() == tgt_tbl.casefold()) else tt
        tbl_node = exp.Table(
            this=exp.to_identifier(tt),
            alias=exp.TableAlias(this=exp.to_identifier(t_qual)) if t_qual != tt else None,
        )
        new_joins.append(
            exp.Join(
                this=tbl_node,
                on=exp.EQ(
                    this=exp.Column(this=exp.to_identifier(fc), table=exp.to_identifier(f_qual)),
                    expression=exp.Column(this=exp.to_identifier(tc), table=exp.to_identifier(t_qual)),
                ),
            )
        )
        cur_alias_map[tt.casefold()] = t_qual
    mod.set("joins", new_joins)
    s = _emit_if_valid(mod, schema_index)
    return [("repair_invalid_fk_join", s)] if s else []


def missing_question_table_count(sql: str, question: str, schema_index: SchemaIndex | None) -> int:
    """Count distinctive multi-word schema table names explicitly named in question but absent from SQL."""
    if not schema_index or not question:
        return 0
    tree = strip_comments_and_parse(sql)
    if tree is None:
        return 0
    used_tables = {(t.name or "").casefold() for t in tree.find_all(exp.Table) if t.name}
    q_low = " " + re.sub(r"[^a-z0-9]+", " ", question.casefold()) + " "
    missing = 0
    for tlow in schema_index.tables:
        if "_" not in tlow:
            continue
        phrase = " ".join(p for p in tlow.split("_") if p)
        if len(phrase) < 6:
            continue
        if f" {phrase} " in q_low or f" {phrase}s " in q_low:
            if tlow not in used_tables:
                missing += 1
    return missing


def repair_top_k_limit(
    sql: str, question: str, example: dict, schema_index: SchemaIndex | None = None
) -> list[tuple[str, str]]:
    """Add or adjust LIMIT N when question explicitly asks for top/first N with ORDER BY."""
    tree = strip_comments_and_parse(sql)
    if not isinstance(tree, exp.Select) or tree.args.get("order") is None:
        return []
    m = re.search(r"\b(?:top|first)\s+(\d+)\b", (question or "").casefold())
    if not m:
        return []
    k = int(m.group(1))
    if k <= 0 or k > 50:
        return []
    cur_lim = tree.args.get("limit")
    if cur_lim is not None:
        try:
            if int(cur_lim.expression.this) == k:
                return []
        except Exception:
            pass
    mod = tree.copy()
    mod.set("limit", exp.Limit(expression=exp.Literal.number(k)))
    s = _emit_if_valid(mod, schema_index)
    return [("repair_top_k_limit", s)] if s else []
