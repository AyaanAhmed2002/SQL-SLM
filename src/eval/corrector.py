"""Execution Feedback & Self-Correction Loop for Text-to-SQL."""

from __future__ import annotations
import time
from typing import Any, Callable, Dict, List, Optional
from src.guardrails.sandbox import SQLiteSandbox, ExecutionResult
from src.eval.evaluator import compare_result_sets, has_order_by


class SQLSelfCorrectionLoop:
    """Executes a query, and if a runtime SQLite error occurs, prompts for 1-turn retry."""

    CORRECTION_SYSTEM_PROMPT = (
        "You are an expert SQL engineer. Your previous SQL query produced an execution error. "
        "Review the database schema and the error message, then provide the corrected SQLite query. "
        "Output ONLY the corrected SQL query without explanation or markdown quotes."
    )

    def __init__(self, sandbox: SQLiteSandbox, generate_fn: Callable[[List[Dict[str, str]]], str]):
        self.sandbox = sandbox
        self.generate_fn = generate_fn

    def build_correction_prompt(
        self,
        schema: str,
        question: str,
        failed_sql: str,
        error_message: str,
    ) -> List[Dict[str, str]]:
        """Construct multi-turn conversation providing the error traceback to the model."""
        return [
            {"role": "system", "content": self.CORRECTION_SYSTEM_PROMPT},
            {"role": "user", "content": f"Database Schema:\n{schema}\n\nQuestion:\n{question}"},
            {"role": "assistant", "content": failed_sql},
            {
                "role": "user",
                "content": (
                    f"Execution of the query above failed with the following SQLite error:\n"
                    f"`{error_message}`\n\n"
                    "Please analyze the error against the schema and output the corrected SQLite query."
                ),
            },
        ]

    def execute_with_self_correction(
        self,
        schema: str,
        question: str,
        initial_sql: str,
        gold_sql: str,
    ) -> Dict[str, Any]:
        """Attempt initial query; if execution fails, perform 1-turn self-correction."""
        # Step 1: Initial Execution
        t0 = time.perf_counter()
        init_res = self.sandbox.execute(initial_sql)

        # Step 2: Gold Execution
        gold_res = self.sandbox.execute(gold_sql)
        order_matters = has_order_by(gold_sql)

        initial_match = False
        if init_res.success and gold_res.success:
            initial_match = compare_result_sets(gold_res.rows, init_res.rows, check_order=order_matters)

        # If initial query succeeded, no correction needed
        if init_res.success:
            return {
                "corrected": False,
                "initial_sql": initial_sql,
                "final_sql": initial_sql,
                "initial_match": initial_match,
                "final_match": initial_match,
                "initial_error": None,
                "recovered": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # Step 3: Self-Correction Retry
        retry_prompt = self.build_correction_prompt(
            schema=schema,
            question=question,
            failed_sql=initial_sql,
            error_message=init_res.error or "Syntax or Execution Error",
        )
        corrected_sql = self.generate_fn(retry_prompt)

        # Step 4: Re-execution of corrected SQL
        retry_res = self.sandbox.execute(corrected_sql)
        final_match = False
        if retry_res.success and gold_res.success:
            final_match = compare_result_sets(gold_res.rows, retry_res.rows, check_order=order_matters)

        recovered = (not initial_match) and final_match

        return {
            "corrected": True,
            "initial_sql": initial_sql,
            "final_sql": corrected_sql,
            "initial_match": initial_match,
            "final_match": final_match,
            "initial_error": init_res.error,
            "retry_error": retry_res.error if not retry_res.success else None,
            "recovered": recovered,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
