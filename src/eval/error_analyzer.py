"""10-Category Failure Taxonomy and Diagnostic Error Analyzer for Text-to-SQL."""

from __future__ import annotations
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import sqlglot


@dataclass
class FailureDiagnosis:
    category: str
    explanation: str
    sample_question: str
    gold_sql: str
    pred_sql: str
    gold_rows_preview: str
    pred_rows_preview: str
    error_trace: Optional[str] = None


class SQLErrorAnalyzer:
    """Classifies prediction mismatches into a 10-category failure taxonomy."""

    CATEGORIES = [
        "Schema Hallucination (Invalid Column/Table)",
        "Incorrect Join Path / Foreign Key Misalignment",
        "Missing or Extra Filter Condition (WHERE Clause Mismatch)",
        "GROUP BY or Aggregation Calculation Error",
        "ORDER BY Direction or Missing LIMIT",
        "Nested Subquery / Set Operation Error",
        "Case Sensitivity / String Literal Mismatch",
        "Logical Operator Confusion (AND vs OR)",
        "NULL Value Handling Inconsistency",
        "SQLite Dialect / Unsupported Function Error",
    ]

    @classmethod
    def diagnose_failure(
        cls,
        question: str,
        gold_sql: str,
        pred_sql: str,
        error_msg: Optional[str] = None,
        gold_rows: Optional[List] = None,
        pred_rows: Optional[List] = None,
    ) -> FailureDiagnosis:
        """Diagnose the root cause of an execution mismatch or query failure."""
        err_lower = (error_msg or "").lower()

        # 1. Schema Hallucination
        if "no such column" in err_lower or "no such table" in err_lower:
            return FailureDiagnosis(
                category="Schema Hallucination (Invalid Column/Table)",
                explanation=f"The model invented a column or table not present in the DDL: {error_msg}",
                sample_question=question,
                gold_sql=gold_sql,
                pred_sql=pred_sql,
                gold_rows_preview=str(gold_rows[:2]) if gold_rows else "[]",
                pred_rows_preview="[]",
                error_trace=error_msg,
            )

        # 2. Syntax / Dialect error
        if "syntax error" in err_lower or "near" in err_lower:
            return FailureDiagnosis(
                category="SQLite Dialect / Unsupported Function Error",
                explanation=f"SQLite parser rejected the query syntax: {error_msg}",
                sample_question=question,
                gold_sql=gold_sql,
                pred_sql=pred_sql,
                gold_rows_preview=str(gold_rows[:2]) if gold_rows else "[]",
                pred_rows_preview="[]",
                error_trace=error_msg,
            )

        # Parse ASTs if both execute
        g_upper = gold_sql.upper()
        p_upper = pred_sql.upper()

        # 3. Join path error
        g_joins = len(re.findall(r"\bJOIN\b", g_upper))
        p_joins = len(re.findall(r"\bJOIN\b", p_upper))
        if g_joins != p_joins:
            return FailureDiagnosis(
                category="Incorrect Join Path / Foreign Key Misalignment",
                explanation=(
                    f"Gold SQL requires {g_joins} JOIN(s), but predicted SQL used {p_joins} JOIN(s)."
                ),
                sample_question=question,
                gold_sql=gold_sql,
                pred_sql=pred_sql,
                gold_rows_preview=str(gold_rows[:2]) if gold_rows else "[]",
                pred_rows_preview=str(pred_rows[:2]) if pred_rows else "[]",
            )

        # 4. Group By / Aggregation error
        g_has_group = "GROUP BY" in g_upper
        p_has_group = "GROUP BY" in p_upper
        if g_has_group != p_has_group:
            return FailureDiagnosis(
                category="GROUP BY or Aggregation Calculation Error",
                explanation="Model omitted or incorrectly included a GROUP BY clause.",
                sample_question=question,
                gold_sql=gold_sql,
                pred_sql=pred_sql,
                gold_rows_preview=str(gold_rows[:2]) if gold_rows else "[]",
                pred_rows_preview=str(pred_rows[:2]) if pred_rows else "[]",
            )

        # 5. Order By / Limit error
        g_has_order = "ORDER BY" in g_upper
        p_has_order = "ORDER BY" in p_upper
        if g_has_order != p_has_order or ("LIMIT" in g_upper and "LIMIT" not in p_upper):
            return FailureDiagnosis(
                category="ORDER BY Direction or Missing LIMIT",
                explanation="Mismatch in ORDER BY ordering clause or row count LIMIT constraint.",
                sample_question=question,
                gold_sql=gold_sql,
                pred_sql=pred_sql,
                gold_rows_preview=str(gold_rows[:2]) if gold_rows else "[]",
                pred_rows_preview=str(pred_rows[:2]) if pred_rows else "[]",
            )

        # 6. Subquery error
        g_select_count = len(re.findall(r"\bSELECT\b", g_upper))
        p_select_count = len(re.findall(r"\bSELECT\b", p_upper))
        if g_select_count != p_select_count:
            return FailureDiagnosis(
                category="Nested Subquery / Set Operation Error",
                explanation="Gold query required a nested subquery or set operation (INTERSECT/EXCEPT) omitted by model.",
                sample_question=question,
                gold_sql=gold_sql,
                pred_sql=pred_sql,
                gold_rows_preview=str(gold_rows[:2]) if gold_rows else "[]",
                pred_rows_preview=str(pred_rows[:2]) if pred_rows else "[]",
            )

        # 7. Logical operator error
        if (" AND " in g_upper and " OR " in p_upper) or (" OR " in g_upper and " AND " in p_upper):
            return FailureDiagnosis(
                category="Logical Operator Confusion (AND vs OR)",
                explanation="Model inverted boolean filtering logic between AND and OR.",
                sample_question=question,
                gold_sql=gold_sql,
                pred_sql=pred_sql,
                gold_rows_preview=str(gold_rows[:2]) if gold_rows else "[]",
                pred_rows_preview=str(pred_rows[:2]) if pred_rows else "[]",
            )

        # Default fallback: Filter value or predicate mismatch
        return FailureDiagnosis(
            category="Missing or Extra Filter Condition (WHERE Clause Mismatch)",
            explanation="WHERE clause predicate values or comparison operators differ from ground truth.",
            sample_question=question,
            gold_sql=gold_sql,
            pred_sql=pred_sql,
            gold_rows_preview=str(gold_rows[:2]) if gold_rows else "[]",
            pred_rows_preview=str(pred_rows[:2]) if pred_rows else "[]",
        )

    @classmethod
    def generate_error_report(cls, failures: List[FailureDiagnosis]) -> Dict[str, Any]:
        """Aggregate taxonomy distribution with concrete case studies."""
        counts = {cat: 0 for cat in cls.CATEGORIES}
        examples_by_cat = {cat: [] for cat in cls.CATEGORIES}

        for f in failures:
            cat = f.category
            if cat in counts:
                counts[cat] += 1
                if len(examples_by_cat[cat]) < 2:
                    examples_by_cat[cat].append({
                        "question": f.sample_question,
                        "gold_sql": f.gold_sql,
                        "pred_sql": f.pred_sql,
                        "explanation": f.explanation,
                        "gold_rows": f.gold_rows_preview,
                        "pred_rows": f.pred_rows_preview,
                    })

        total = len(failures)
        ranked = sorted(
            [
                {
                    "category": k,
                    "count": v,
                    "percentage": round(v / max(1, total) * 100, 1),
                    "examples": examples_by_cat[k],
                }
                for k, v in counts.items()
            ],
            key=lambda x: x["count"],
            reverse=True,
        )

        return {
            "total_failures": total,
            "ranked_taxonomy": ranked,
        }
