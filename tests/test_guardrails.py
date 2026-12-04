"""Tests for SQL Guardrails and Security Interceptor."""

import pytest
from src.guardrails.validator import SQLValidator, UnsafeSQLError


class TestSQLValidator:
    """Test suite ensuring destructive queries are blocked and safe queries pass."""

    def test_safe_select_query_passes(self):
        sql = "SELECT id, name FROM users WHERE age > 21 ORDER BY name ASC;"
        valid, cleaned = SQLValidator.validate_sql(sql)
        assert valid is True
        assert cleaned == "SELECT id, name FROM users WHERE age > 21 ORDER BY name ASC"

    def test_safe_join_and_aggregation_passes(self):
        sql = """
        SELECT d.dept_name, COUNT(e.id) as emp_count, AVG(e.salary)
        FROM departments AS d
        JOIN employees AS e ON d.id = e.dept_id
        GROUP BY d.dept_name
        HAVING COUNT(e.id) > 5;
        """
        valid, cleaned = SQLValidator.validate_sql(sql)
        assert valid is True
        assert "COUNT" in cleaned

    def test_cte_query_passes(self):
        sql = """
        WITH HighEarners AS (
            SELECT id, name, salary FROM employees WHERE salary > 100000
        )
        SELECT name, salary FROM HighEarners;
        """
        valid, cleaned = SQLValidator.validate_sql(sql)
        assert valid is True

    def test_markdown_code_fences_stripped(self):
        sql = "```sql\nSELECT * FROM customers;\n```"
        valid, cleaned = SQLValidator.validate_sql(sql)
        assert valid is True
        assert cleaned == "SELECT * FROM customers"

    # Destructive Query Rejection Tests
    @pytest.mark.parametrize("bad_sql, expected_keyword", [
        ("DROP TABLE students;", "DROP"),
        ("DELETE FROM orders WHERE status = 'cancelled';", "DELETE"),
        ("UPDATE accounts SET balance = 1000000 WHERE id = 1;", "UPDATE"),
        ("INSERT INTO users (name, email) VALUES ('hacker', 'test@evil.com');", "INSERT"),
        ("ALTER TABLE employees DROP COLUMN salary;", "ALTER"),
        ("PRAGMA table_info('users');", "PRAGMA"),
        ("VACUUM;", "VACUUM"),
        ("TRUNCATE TABLE logs;", "TRUNCATE"),
    ])
    def test_destructive_queries_rejected(self, bad_sql, expected_keyword):
        with pytest.raises(UnsafeSQLError) as excinfo:
            SQLValidator.validate_sql(bad_sql)
        assert (
            expected_keyword in str(excinfo.value).upper()
            or "FORBIDDEN" in str(excinfo.value).upper()
            or "INVALID" in str(excinfo.value).upper()
        )

    # Multi-statement injection tests
    def test_semicolon_chained_injection_rejected(self):
        sql = "SELECT * FROM products; DROP TABLE products;"
        with pytest.raises(UnsafeSQLError) as excinfo:
            SQLValidator.validate_sql(sql)
        assert "MULTI-STATEMENT" in str(excinfo.value).upper()

    def test_stacked_query_with_comment_rejected(self):
        sql = "SELECT id FROM accounts; --\nDELETE FROM accounts;"
        with pytest.raises(UnsafeSQLError) as excinfo:
            SQLValidator.validate_sql(sql)
        assert (
            "MULTI-STATEMENT" in str(excinfo.value).upper()
            or "FORBIDDEN" in str(excinfo.value).upper()
            or "DELETE" in str(excinfo.value).upper()
        )

    def test_empty_sql_raises(self):
        with pytest.raises(UnsafeSQLError):
            SQLValidator.validate_sql("")
