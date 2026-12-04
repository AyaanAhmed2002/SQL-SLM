"""SQLite Execution Sandbox with Read-Only Mode and Watchdog Timeout."""

from __future__ import annotations
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple
from src.guardrails.validator import SQLValidator, UnsafeSQLError


@dataclass
class ExecutionResult:
    """Result from sandboxed SQL execution."""
    success: bool
    rows: List[Tuple[Any, ...]]
    columns: List[str]
    latency_ms: float
    error: Optional[str] = None
    row_count: int = 0
    truncated: bool = False


class SQLiteSandbox:
    """Safe SQLite sandbox executing queries in read-only mode with timeout and limits."""

    def __init__(
        self,
        db_path: str | Path,
        timeout_seconds: float = 2.0,
        row_limit: int = 100,
        enforce_validator: bool = True,
    ):
        self.db_path = Path(db_path).resolve()
        self.timeout_seconds = timeout_seconds
        self.row_limit = row_limit
        self.enforce_validator = enforce_validator

        if not self.db_path.exists():
            raise FileNotFoundError(f"Database file not found: {self.db_path}")

    def _get_read_only_connection(self) -> sqlite3.Connection:
        """Create a connection explicitly opened in SQLite URI read-only mode."""
        # Convert path to URI format for Windows/Linux compatibility
        abs_path = str(self.db_path).replace("\\", "/")
        uri = f"file:///{abs_path}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=self.timeout_seconds)
        conn.text_factory = lambda b: b.decode(errors="ignore") if isinstance(b, bytes) else str(b)
        return conn

    def execute(self, sql_query: str) -> ExecutionResult:
        """Safely execute SQL query under watchdog timer and row caps.
        
        Args:
            sql_query: The SQL query to execute.
            
        Returns:
            ExecutionResult dataclass containing outcome, rows, latency, and error.
        """
        # 1. Static security validation
        if self.enforce_validator:
            try:
                _, cleaned_sql = SQLValidator.validate_sql(sql_query)
            except UnsafeSQLError as e:
                return ExecutionResult(
                    success=False,
                    rows=[],
                    columns=[],
                    latency_ms=0.0,
                    error=f"Guardrail Rejection: {str(e)}",
                )
        else:
            cleaned_sql = SQLValidator.sanitize_sql(sql_query)

        start_time = time.perf_counter()
        conn = None

        try:
            conn = self._get_read_only_connection()

            # Configure watchdog progress handler (interrupt if instruction count / time exceeded)
            # sqlite3 progress handler fires every N virtual machine opcodes
            deadline = time.time() + self.timeout_seconds
            def progress_handler() -> int:
                if time.time() > deadline:
                    return 1  # 1 interrupts the query
                return 0

            conn.set_progress_handler(progress_handler, 1000)

            cursor = conn.cursor()
            cursor.execute(cleaned_sql)

            # Extract column names if available
            columns = [col[0] for col in cursor.description] if cursor.description else []

            # Fetch rows with row_limit cap
            fetched_rows = cursor.fetchmany(self.row_limit + 1)
            truncated = len(fetched_rows) > self.row_limit
            rows = fetched_rows[: self.row_limit]

            elapsed_ms = (time.perf_counter() - start_time) * 1000.0

            return ExecutionResult(
                success=True,
                rows=rows,
                columns=columns,
                latency_ms=round(elapsed_ms, 2),
                error=None,
                row_count=len(rows),
                truncated=truncated,
            )

        except sqlite3.OperationalError as e:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            error_str = str(e)
            if "interrupted" in error_str.lower() or time.time() > deadline:
                error_str = f"Query Execution Timeout (> {self.timeout_seconds}s limit exceeded)"
            return ExecutionResult(
                success=False,
                rows=[],
                columns=[],
                latency_ms=round(elapsed_ms, 2),
                error=f"SQLite OperationalError: {error_str}",
            )
        except Exception as e:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return ExecutionResult(
                success=False,
                rows=[],
                columns=[],
                latency_ms=round(elapsed_ms, 2),
                error=f"Execution Exception: {type(e).__name__}: {str(e)}",
            )
        finally:
            if conn:
                try:
                    conn.close()
                except Exception:
                    pass
