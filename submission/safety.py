"""Safety, prompt-injection sanitization, SQL validation, and budget guards."""
import json
import re
import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError

MAX_SQL_BYTES = 16000
MAX_RETRIEVE_CHARS = 2000

_FORBIDDEN_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Create,
    exp.Drop,
    exp.Command,
    exp.Into,
    exp.Alter,
    exp.Pragma,
    exp.Attach,
)


def strip_comments_and_parse(sql: str):
    """Parse single read-only SQLite query and strip untrusted SQL comments."""
    if not isinstance(sql, str) or not sql.strip():
        return None
    if len(sql.encode("utf-8")) > MAX_SQL_BYTES:
        return None
    try:
        statements = sqlglot.parse(sql, read="sqlite")
    except (ParseError, TokenError, RecursionError, ValueError):
        return None
    if len(statements) != 1 or statements[0] is None:
        return None
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.SetOperation)):
        return None
    if any(isinstance(node, _FORBIDDEN_NODES) for node in tree.walk()):
        return None
    # Strip any comments from AST nodes so untrusted text cannot leak downstream.
    for node in tree.walk():
        if hasattr(node, "comments") and node.comments:
            node.comments = None
    return tree


_FORBIDDEN_TABLES = {
    "sqlite_master",
    "sqlite_schema",
    "sqlite_temp_master",
    "sqlite_temp_schema",
}


def is_valid_readonly_sql(sql: str, allowed_tables: set[str] | None = None) -> bool:
    """Validate SQL matches mp3_sql/sqlite_tool.py rules."""
    tree = strip_comments_and_parse(sql)
    if tree is None:
        return False
    try:
        emitted = tree.sql(dialect="sqlite")
    except Exception:
        return False
    if len(emitted.encode("utf-8")) > MAX_SQL_BYTES:
        return False
    cte_names = {
        cte.alias_or_name.casefold()
        for cte in tree.find_all(exp.CTE)
        if cte.alias_or_name
    }
    allowed_low = {t.casefold() for t in allowed_tables} if allowed_tables is not None else None
    for table in tree.find_all(exp.Table):
        name = (table.name or "").casefold()
        if not name:
            continue
        if name in _FORBIDDEN_TABLES:
            return False
        if allowed_low is not None and name not in allowed_low and name not in cte_names:
            return False
    return True


def sanitize_untrusted_text(text: str, max_len: int = 1000) -> str:
    """Sanitize untrusted question/retrieval/cell text before lexical matching.

    Treats all natural language and cell contents strictly as passive data tokens,
    stripping control characters and bounding length.
    """
    if not isinstance(text, str):
        return ""
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", text)
    return cleaned[:max_len]


def build_safe_probe_sql(
    table_name: str, col_name: str, schema: list[dict], limit: int = 50, value_hint: str = "",
) -> str | None:
    """Construct a schema-verified read-only DISTINCT probe query using SQLGlot quoting."""
    if not schema:
        return None
    matched_table = None
    matched_col = None
    t_low = table_name.casefold()
    c_low = col_name.casefold()
    for tbl in schema:
        if tbl["name"].casefold() == t_low:
            matched_table = tbl["name"]
            for col in tbl["columns"]:
                if col["name"].casefold() == c_low:
                    matched_col = col["name"]
                    break
            break
    if not matched_table or not matched_col:
        return None
    col_expr = exp.Column(this=exp.to_identifier(matched_col, quoted=True))
    tbl_expr = exp.Table(this=exp.to_identifier(matched_table, quoted=True))
    query = (
        exp.select(col_expr)
        .distinct()
        .from_(tbl_expr)
        .where(exp.Not(this=exp.Is(this=col_expr.copy(), expression=exp.Null())))
        .limit(max(1, min(int(limit), 100)))
    )
    value_hint = value_hint.strip().casefold()
    if value_hint and value_hint != "null" and len(value_hint) <= 100:
        normalized = exp.Lower(this=exp.Trim(this=exp.Cast(this=col_expr.copy(), to=exp.DataType.build("TEXT"))))
        target = exp.Literal.string(value_hint)
        priority = exp.Case(ifs=[
            exp.If(this=exp.EQ(this=normalized.copy(), expression=target.copy()),
                   true=exp.Literal.number(0)),
            exp.If(this=exp.GT(this=exp.Anonymous(this="INSTR", expressions=[normalized, target]),
                              expression=exp.Literal.number(0)),
                   true=exp.Literal.number(1)),
        ], default=exp.Literal.number(2))
        query = query.order_by(priority, col_expr.copy())
    sql = query.sql(dialect="sqlite")
    if len(sql.encode("utf-8")) > MAX_SQL_BYTES:
        return None
    return sql


def sanitize_retrieve_query(question: str, extra_terms: str = "") -> str:
    """Build a bounded, safe lexical retrieval query from passive question tokens."""
    clean_q = sanitize_untrusted_text(question, max_len=1500)
    clean_e = sanitize_untrusted_text(extra_terms, max_len=400)
    combined = (clean_q + " " + clean_e).strip()
    if not combined:
        combined = "SELECT"
    return combined[:MAX_RETRIEVE_CHARS]


def action_identity(action: dict) -> str:
    """Canonical identity matching mp3_sql.environment.Episode.step."""
    return json.dumps(action, sort_keys=True)


def can_take_action(action: dict, observation: dict, used_identities: set[str]) -> bool:
    """Verify action will be accepted by Episode.step without raising."""
    if not isinstance(action, dict) or "tool" not in action:
        return False
    tool = action["tool"]
    fields = {
        "schema": {"tool"},
        "execute": {"tool", "sql"},
        "check": {"tool", "sql"},
        "retrieve": {"tool", "query"},
        "repair_hint": {"tool"},
        "submit": {"tool", "sql"},
    }
    if tool not in fields or set(action) != fields[tool]:
        return False
    if tool in ("execute", "check", "submit"):
        sql = action["sql"]
        if not isinstance(sql, str) or len(sql.encode("utf-8")) > MAX_SQL_BYTES:
            return False
    if tool == "retrieve":
        q = action["query"]
        if not isinstance(q, str) or len(q) > MAX_RETRIEVE_CHARS:
            return False
    if tool == "submit":
        return True
    if observation.get("remaining", 0) <= 0:
        return False
    if action_identity(action) in used_identities:
        return False
    if tool == "repair_hint":
        issue_sql = observation.get("issue_sql", "")
        history = observation.get("history", [])
        if not any(
            ev.get("tool") in ("execute", "check") and ev.get("sql") == issue_sql
            for ev in history
        ):
            return False
    return True
