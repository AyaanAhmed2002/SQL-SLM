"""Tests for SQLite Execution Sandbox."""

import sqlite3
import pytest
from src.guardrails.sandbox import SQLiteSandbox


@pytest.fixture
def sample_sqlite_db(tmp_path):
    """Create a temporary populated SQLite database."""
    db_file = tmp_path / "test_company.sqlite"
    conn = sqlite3.connect(str(db_file))
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE employees (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT,
            salary REAL,
            bonus REAL
        );
    """)
    employees = [
        (1, "Alice", "Engineering", 95000.0, 5000.0),
        (2, "Bob", "Engineering", 80000.0, None),
        (3, "Charlie", "Marketing", 65000.0, 3000.0),
        (4, "Dana", "Sales", 72000.0, 10000.0),
        (5, "Evan", "Marketing", 60000.0, None),
    ]
    cur.executemany("INSERT INTO employees VALUES (?, ?, ?, ?, ?);", employees)
    conn.commit()
    conn.close()
    return db_file


class TestSQLiteSandbox:
    """Test suite for SQLiteSandbox read-only mode, timeouts, and caps."""

    def test_successful_select(self, sample_sqlite_db):
        sandbox = SQLiteSandbox(sample_sqlite_db)
        res = sandbox.execute("SELECT name, salary FROM employees WHERE salary > 70000 ORDER BY salary DESC;")
        assert res.success is True
        assert res.row_count == 3
        assert res.columns == ["name", "salary"]
        assert res.rows[0] == ("Alice", 95000.0)
        assert res.rows[1] == ("Bob", 80000.0)
        assert res.rows[2] == ("Dana", 72000.0)

    def test_read_only_mode_blocks_modification(self, sample_sqlite_db):
        # Disable validator to test that SQLite read-only URI blocks it at engine level
        sandbox = SQLiteSandbox(sample_sqlite_db, enforce_validator=False)
        res = sandbox.execute("UPDATE employees SET salary = 999999 WHERE id = 1;")
        assert res.success is False
        assert "readonly" in str(res.error).lower() or "operationalerror" in str(res.error).lower()

    def test_row_limit_enforcement(self, sample_sqlite_db):
        sandbox = SQLiteSandbox(sample_sqlite_db, row_limit=2)
        res = sandbox.execute("SELECT * FROM employees;")
        assert res.success is True
        assert res.row_count == 2
        assert res.truncated is True

    def test_query_timeout_watchdog(self, sample_sqlite_db):
        # A runaway recursive query that produces infinite rows
        infinite_sql = """
        WITH RECURSIVE cnt(x) AS (
            SELECT 1
            UNION ALL
            SELECT x+1 FROM cnt
        )
        SELECT COUNT(*) FROM cnt;
        """
        sandbox = SQLiteSandbox(sample_sqlite_db, timeout_seconds=0.5)
        res = sandbox.execute(infinite_sql)
        assert res.success is False
        assert "timeout" in str(res.error).lower() or "interrupted" in str(res.error).lower()

    def test_syntax_error_handling(self, sample_sqlite_db):
        sandbox = SQLiteSandbox(sample_sqlite_db, enforce_validator=False)
        res = sandbox.execute("SELECT non_existent_col FROM employees;")
        assert res.success is False
        assert "no such column" in str(res.error).lower()
