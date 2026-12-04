"""Data Cleaning, Verification, and Statistical Analysis for Spider."""

from __future__ import annotations
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import sqlglot
from src.guardrails.sandbox import SQLiteSandbox


@dataclass
class CleaningReport:
    """Summary of data cleaning and verification process."""
    total_parsed: int = 0
    valid_retained: int = 0
    duplicates_dropped: int = 0
    failing_gold_dropped: int = 0
    missing_db_dropped: int = 0
    drop_reasons: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_parsed": self.total_parsed,
            "valid_retained": self.valid_retained,
            "duplicates_dropped": self.duplicates_dropped,
            "failing_gold_dropped": self.failing_gold_dropped,
            "missing_db_dropped": self.missing_db_dropped,
            "drop_reasons": self.drop_reasons,
            "retention_rate": round(self.valid_retained / max(1, self.total_parsed) * 100, 2),
        }


class DataCleaner:
    """Validates raw text-to-SQL datasets and compiles descriptive statistics."""

    def __init__(self, db_root_dir: str | Path):
        self.db_root_dir = Path(db_root_dir).resolve()

    def resolve_db_path(self, db_id: str) -> Optional[Path]:
        """Locate SQLite database file for a given db_id."""
        candidate = self.db_root_dir / db_id / f"{db_id}.sqlite"
        if candidate.exists():
            return candidate
        candidate2 = self.db_root_dir / f"{db_id}.sqlite"
        if candidate2.exists():
            return candidate2
        return None

    def clean_dataset(
        self,
        raw_examples: List[Dict[str, Any]],
        verify_execution: bool = True,
    ) -> Tuple[List[Dict[str, Any]], CleaningReport]:
        """Deduplicate records, verify gold SQL execution, and filter invalid entries."""
        report = CleaningReport(total_parsed=len(raw_examples))
        seen_keys = set()
        clean_examples: List[Dict[str, Any]] = []

        for item in raw_examples:
            db_id = item.get("db_id", "")
            question = item.get("question", "").strip()
            gold_sql = item.get("query") or item.get("gold_sql", "")
            gold_sql = gold_sql.strip()

            if not question or not gold_sql or not db_id:
                report.drop_reasons["empty_fields"] = report.drop_reasons.get("empty_fields", 0) + 1
                continue

            # 1. Deduplication on (db_id, normalized question)
            norm_key = (db_id, question.lower())
            if norm_key in seen_keys:
                report.duplicates_dropped += 1
                report.drop_reasons["duplicate_question"] = report.drop_reasons.get("duplicate_question", 0) + 1
                continue
            seen_keys.add(norm_key)

            # 2. Database existence check (only strictly required when executing queries)
            db_path = self.resolve_db_path(db_id)
            if verify_execution and db_path is None:
                report.missing_db_dropped += 1
                reason = f"db_not_found_{db_id}"
                report.drop_reasons[reason] = report.drop_reasons.get(reason, 0) + 1
                continue

            # 3. Execution verification of Gold SQL
            if verify_execution:
                if db_path is None:
                    continue
                sandbox = SQLiteSandbox(db_path, timeout_seconds=3.0, enforce_validator=False)
                res = sandbox.execute(gold_sql)
                if not res.success:
                    report.failing_gold_dropped += 1
                    err_msg = res.error or "Unknown error"
                    err_key = err_msg.split(":")[0] if ":" in err_msg else err_msg[:40]
                    report.drop_reasons[err_key] = report.drop_reasons.get(err_key, 0) + 1
                    continue

            clean_examples.append({
                "db_id": db_id,
                "question": question,
                "gold_sql": gold_sql,
                "difficulty": item.get("difficulty", "unknown"),
            })

        report.valid_retained = len(clean_examples)
        return clean_examples, report

    @staticmethod
    def compute_dataset_statistics(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze SQL structural feature frequency and difficulty distribution."""
        total = len(examples)
        if total == 0:
            return {}

        difficulties: Dict[str, int] = {}
        join_count = 0
        group_by_count = 0
        having_count = 0
        order_by_count = 0
        subquery_count = 0
        aggregation_count = 0
        distinct_databases = set()

        # Regex patterns for fast clause detection
        re_join = re.compile(r"\bJOIN\b", re.IGNORECASE)
        re_group = re.compile(r"\bGROUP\s+BY\b", re.IGNORECASE)
        re_having = re.compile(r"\bHAVING\b", re.IGNORECASE)
        re_order = re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)
        re_agg = re.compile(r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", re.IGNORECASE)

        for ex in examples:
            sql = ex.get("gold_sql", "")
            db_id = ex.get("db_id", "")
            diff = ex.get("difficulty", "unknown").lower()

            distinct_databases.add(db_id)
            difficulties[diff] = difficulties.get(diff, 0) + 1

            if re_join.search(sql):
                join_count += 1
            if re_group.search(sql):
                group_by_count += 1
            if re_having.search(sql):
                having_count += 1
            if re_order.search(sql):
                order_by_count += 1
            if re_agg.search(sql):
                aggregation_count += 1

            # Subquery check via sqlglot AST or regex
            try:
                parsed = sqlglot.parse_one(sql, read="sqlite")
                subqueries = list(parsed.find_all(sqlglot.exp.Select))
                if len(subqueries) > 1:
                    subquery_count += 1
            except Exception:
                if len(re.findall(r"\bSELECT\b", sql, re.IGNORECASE)) > 1:
                    subquery_count += 1

        return {
            "total_examples": total,
            "unique_databases": len(distinct_databases),
            "difficulty_distribution": {
                k: {"count": v, "pct": round(v / total * 100, 2)}
                for k, v in difficulties.items()
            },
            "clause_frequency": {
                "JOIN": {"count": join_count, "pct": round(join_count / total * 100, 2)},
                "GROUP BY": {"count": group_by_count, "pct": round(group_by_count / total * 100, 2)},
                "HAVING": {"count": having_count, "pct": round(having_count / total * 100, 2)},
                "ORDER BY": {"count": order_by_count, "pct": round(order_by_count / total * 100, 2)},
                "Subqueries": {"count": subquery_count, "pct": round(subquery_count / total * 100, 2)},
                "Aggregations (COUNT/SUM/AVG/MIN/MAX)": {
                    "count": aggregation_count,
                    "pct": round(aggregation_count / total * 100, 2)
                },
            }
        }
