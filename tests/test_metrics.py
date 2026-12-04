"""Tests for Evaluation Metrics: Multiset Execution Accuracy, Float Tolerance, NULLs, and EM."""

import pytest
from src.eval.evaluator import compare_result_sets, exact_match_score


class TestResultComparison:
    """Test suite verifying multiset matching semantics."""

    def test_identical_sets_match(self):
        gold = [(1, "Alice"), (2, "Bob")]
        pred = [(1, "Alice"), (2, "Bob")]
        assert compare_result_sets(gold, pred) is True

    def test_order_invariance_when_order_not_specified(self):
        gold = [(1, "Alice"), (2, "Bob"), (3, "Charlie")]
        pred = [(3, "Charlie"), (1, "Alice"), (2, "Bob")]
        assert compare_result_sets(gold, pred, check_order=False) is True

    def test_order_sensitivity_when_order_specified(self):
        gold = [(1, "Alice"), (2, "Bob")]
        pred = [(2, "Bob"), (1, "Alice")]
        # When check_order=True, mismatched order fails
        assert compare_result_sets(gold, pred, check_order=True) is False

    def test_float_tolerance_matching(self):
        # Difference < 1e-5 should pass
        gold = [(1, 3.1415926)]
        pred = [(1, 3.1415928)]
        assert compare_result_sets(gold, pred, float_tol=1e-5) is True

        # Difference > 1e-5 should fail
        pred_far = [(1, 3.15)]
        assert compare_result_sets(gold, pred_far, float_tol=1e-5) is False

    def test_null_value_semantics(self):
        # None matches None
        gold = [(1, None)]
        pred = [(1, None)]
        assert compare_result_sets(gold, pred) is True

        # None does NOT match empty string or 0
        pred_str = [(1, "")]
        pred_zero = [(1, 0)]
        assert compare_result_sets(gold, pred_str) is False
        assert compare_result_sets(gold, pred_zero) is False

    def test_duplicate_row_count_matters(self):
        # Multisets must match exact frequency
        gold = [(1, "A"), (1, "A"), (2, "B")]
        pred = [(1, "A"), (2, "B"), (2, "B")]
        assert compare_result_sets(gold, pred) is False

    def test_empty_results_match(self):
        assert compare_result_sets([], []) is True
        assert compare_result_sets([(1,)], []) is False

    def test_exact_match_normalized(self):
        # Case and whitespace differences should pass
        sql1 = "SELECT id, name FROM users WHERE age > 18"
        sql2 = "select ID, NAME from USERS where AGE > 18"
        assert exact_match_score(sql1, sql2) is True

        # Different filter should fail
        sql3 = "SELECT id, name FROM users WHERE age > 21"
        assert exact_match_score(sql1, sql3) is False
