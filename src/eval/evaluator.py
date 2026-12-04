"""Evaluation Engine for Text-to-SQL: Execution Accuracy, Exact Match & Valid SQL Rate."""

from __future__ import annotations
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import sqlglot
from src.guardrails.sandbox import SQLiteSandbox, ExecutionResult
from src.guardrails.validator import SQLValidator


def normalize_value(val: Any, float_tol: float = 1e-5) -> Any:
    """Normalize individual SQL cell values for comparison."""
    if val is None:
        return None
    if isinstance(val, float):
        if math.isnan(val):
            return "NaN"
        # Round float to reduce precision noise
        return round(val, 5)
    if isinstance(val, int):
        return val
    # Strings: strip whitespace and normalize line breaks
    if isinstance(val, str):
        return val.strip()
    return str(val)


def canonicalize_row(row: Sequence[Any], float_tol: float = 1e-5) -> Tuple[Any, ...]:
    """Convert a row into a normalized tuple."""
    return tuple(normalize_value(x, float_tol) for x in row)


def row_equals(r1: Sequence[Any], r2: Sequence[Any], float_tol: float = 1e-5) -> bool:
    """Compare two individual rows for equality with float tolerance."""
    if len(r1) != len(r2):
        return False
    for v1, v2 in zip(r1, r2):
        if v1 is None and v2 is None:
            continue
        if v1 is None or v2 is None:
            return False
        if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
            if not math.isclose(float(v1), float(v2), abs_tol=float_tol, rel_tol=float_tol):
                return False
        else:
            if str(v1).strip() != str(v2).strip():
                return False
    return True


def compare_result_sets(
    gold_rows: List[Tuple[Any, ...]],
    pred_rows: List[Tuple[Any, ...]],
    check_order: bool = False,
    float_tol: float = 1e-5,
) -> bool:
    """Compare execution result sets.
    
    Args:
        gold_rows: Expected rows from gold SQL.
        pred_rows: Actual rows from predicted SQL.
        check_order: Whether row order must strictly match (e.g. when ORDER BY is in gold).
        float_tol: Absolute tolerance for numeric comparisons.
        
    Returns:
        True if result sets match under the documented comparison rules.
    """
    if len(gold_rows) != len(pred_rows):
        return False

    if len(gold_rows) == 0:
        return True

    # Check column width matches
    if len(gold_rows[0]) != len(pred_rows[0]):
        return False

    # 1. Order-sensitive comparison
    if check_order:
        return all(row_equals(g, p, float_tol) for g, p in zip(gold_rows, pred_rows))

    # 2. Multiset (order-insensitive) comparison
    # Count frequencies of canonicalized rows
    gold_canon = [canonicalize_row(r, float_tol) for r in gold_rows]
    pred_canon = [canonicalize_row(r, float_tol) for r in pred_rows]

    gold_counter = Counter(gold_canon)
    pred_counter = Counter(pred_canon)

    return gold_counter == pred_counter


def has_order_by(sql: str) -> bool:
    """Check if SQL query explicitly specifies an ORDER BY clause."""
    try:
        parsed = sqlglot.parse_one(sql, read="sqlite")
        return parsed.find(sqlglot.exp.Order) is not None
    except Exception:
        return bool(re.search(r"\bORDER\s+BY\b", sql, re.IGNORECASE))


def exact_match_score(gold_sql: str, pred_sql: str) -> bool:
    """Calculate normalized Exact Match (EM) score using AST transpilation."""
    try:
        norm_gold = sqlglot.transpile(
            SQLValidator.sanitize_sql(gold_sql),
            read="sqlite",
            write="sqlite",
            pretty=False,
            identify=False
        )[0].strip().lower()
        norm_pred = sqlglot.transpile(
            SQLValidator.sanitize_sql(pred_sql),
            read="sqlite",
            write="sqlite",
            pretty=False,
            identify=False
        )[0].strip().lower()
        return norm_gold == norm_pred
    except Exception:
        # Fallback to normalized regex token match
        g_clean = " ".join(SQLValidator.sanitize_sql(gold_sql).lower().split())
        p_clean = " ".join(SQLValidator.sanitize_sql(pred_sql).lower().split())
        return g_clean == p_clean


@dataclass
class QueryEvalReport:
    """Evaluation report for a single query."""
    question: str
    gold_sql: str
    pred_sql: str
    execution_match: bool
    exact_match: bool
    valid_sql: bool
    gold_error: Optional[str]
    pred_error: Optional[str]
    latency_ms: float
    gold_row_count: int
    pred_row_count: int
    difficulty: Optional[str] = None


def evaluate_single_query(
    db_path: str,
    gold_sql: str,
    pred_sql: str,
    question: str = "",
    difficulty: Optional[str] = None,
    timeout_seconds: float = 2.0,
) -> QueryEvalReport:
    """Execute and evaluate a single predicted SQL against gold SQL."""
    sandbox = SQLiteSandbox(db_path, timeout_seconds=timeout_seconds, enforce_validator=True)

    # Execute Gold SQL
    gold_res = sandbox.execute(gold_sql)

    # Execute Predicted SQL
    pred_res = sandbox.execute(pred_sql)

    valid_sql = pred_res.success
    exact_match = exact_match_score(gold_sql, pred_sql)

    # Execution accuracy comparison
    execution_match = False
    if gold_res.success and pred_res.success:
        order_matters = has_order_by(gold_sql)
        execution_match = compare_result_sets(
            gold_res.rows, pred_res.rows, check_order=order_matters
        )

    return QueryEvalReport(
        question=question,
        gold_sql=gold_sql,
        pred_sql=pred_sql,
        execution_match=execution_match,
        exact_match=exact_match,
        valid_sql=valid_sql,
        gold_error=gold_res.error,
        pred_error=pred_res.error,
        latency_ms=pred_res.latency_ms,
        gold_row_count=gold_res.row_count,
        pred_row_count=pred_res.row_count,
        difficulty=difficulty,
    )


class TextToSQLEvaluator:
    """Evaluates a batch of predictions across multiple database instances."""

    def __init__(self, db_root_dir: str):
        self.db_root_dir = db_root_dir

    def evaluate_batch(
        self,
        records: List[Dict[str, Any]],
        show_progress: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate a list of sample dictionaries.
        
        Each item in records must contain:
        - db_id
        - question
        - gold_sql (or query)
        - pred_sql (or predicted_query)
        - difficulty (optional)
        """
        import os
        from pathlib import Path
        from tqdm import tqdm

        reports: List[QueryEvalReport] = []
        iterator = tqdm(records, desc="Evaluating SQL") if show_progress else records

        for item in iterator:
            db_id = item["db_id"]
            gold = item.get("gold_sql") or item.get("query", "")
            pred = item.get("pred_sql") or item.get("predicted_query", "")
            q = item.get("question", "")
            diff = item.get("difficulty", "unknown")

            # Resolve db path
            db_path = Path(self.db_root_dir) / db_id / f"{db_id}.sqlite"
            if not db_path.exists():
                # Try direct file
                db_path = Path(self.db_root_dir) / f"{db_id}.sqlite"

            if not db_path.exists():
                reports.append(
                    QueryEvalReport(
                        question=q,
                        gold_sql=gold,
                        pred_sql=pred,
                        execution_match=False,
                        exact_match=False,
                        valid_sql=False,
                        gold_error=f"Database file not found: {db_path}",
                        pred_error=f"Database file not found: {db_path}",
                        latency_ms=0.0,
                        gold_row_count=0,
                        pred_row_count=0,
                        difficulty=diff,
                    )
                )
                continue

            report = evaluate_single_query(
                db_path=str(db_path),
                gold_sql=gold,
                pred_sql=pred,
                question=q,
                difficulty=diff,
            )
            reports.append(report)

        # Aggregate metrics
        total = len(reports)
        if total == 0:
            return {"total": 0, "execution_accuracy": 0.0, "exact_match": 0.0, "valid_sql_rate": 0.0}

        ex_acc = sum(1 for r in reports if r.execution_match) / total
        em_acc = sum(1 for r in reports if r.exact_match) / total
        valid_rate = sum(1 for r in reports if r.valid_sql) / total
        latencies = [r.latency_ms for r in reports if r.valid_sql]
        avg_lat = sum(latencies) / len(latencies) if latencies else 0.0

        # Breakdown by difficulty
        diff_stats = {}
        for diff_level in ["easy", "medium", "hard", "extra"]:
            matching = [r for r in reports if r.difficulty and r.difficulty.lower() == diff_level]
            if matching:
                diff_stats[diff_level] = {
                    "count": len(matching),
                    "execution_accuracy": round(sum(1 for r in matching if r.execution_match) / len(matching), 4),
                    "exact_match": round(sum(1 for r in matching if r.exact_match) / len(matching), 4),
                    "valid_sql_rate": round(sum(1 for r in matching if r.valid_sql) / len(matching), 4),
                }

        return {
            "total_queries": total,
            "execution_accuracy": round(ex_acc, 4),
            "exact_match_accuracy": round(em_acc, 4),
            "valid_sql_rate": round(valid_rate, 4),
            "avg_latency_ms": round(avg_lat, 2),
            "difficulty_breakdown": diff_stats,
            "reports": reports,
        }
