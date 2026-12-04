"""Unit tests for Phase 4 Analysis Modules: Bootstrap CI, Error Taxonomy, and Self-Correction."""

import pytest
from src.eval.bootstrap import calculate_bootstrap_ci
from src.eval.error_analyzer import SQLErrorAnalyzer, FailureDiagnosis
from src.eval.corrector import SQLSelfCorrectionLoop
from src.guardrails.sandbox import SQLiteSandbox


def test_bootstrap_ci_calculation():
    # 80 ones, 20 zeros -> mean 0.80
    data = [1] * 80 + [0] * 20
    ci = calculate_bootstrap_ci(data, n_bootstrap=500, seed=42)
    assert ci["mean"] == 0.80
    assert 0.70 <= ci["lower_bound"] <= 0.78
    assert 0.82 <= ci["upper_bound"] <= 0.89
    assert "95% CI" in ci["ci_string"]


def test_error_analyzer_taxonomy():
    diagnosis = SQLErrorAnalyzer.diagnose_failure(
        question="Find all singers who won awards",
        gold_sql="SELECT name FROM singer WHERE awards > 0",
        pred_sql="SELECT name FROM singer WHERE non_existent_col > 0",
        error_msg="SQLite OperationalError: no such column: non_existent_col",
    )
    assert "Schema Hallucination" in diagnosis.category

    report = SQLErrorAnalyzer.generate_error_report([diagnosis])
    assert report["total_failures"] == 1
    assert report["ranked_taxonomy"][0]["category"] == "Schema Hallucination (Invalid Column/Table)"


def test_self_correction_prompt_builder(tmp_path):
    db_file = tmp_path / "test.sqlite"
    import sqlite3
    conn = sqlite3.connect(str(db_file))
    conn.execute("CREATE TABLE t (id INT);")
    conn.commit()
    conn.close()

    sandbox = SQLiteSandbox(db_file)
    loop = SQLSelfCorrectionLoop(sandbox, generate_fn=lambda p: "SELECT id FROM t;")
    prompt = loop.build_correction_prompt(
        schema="CREATE TABLE t (id INT);",
        question="Show IDs",
        failed_sql="SELECT fake FROM t;",
        error_message="no such column: fake",
    )
    assert len(prompt) == 4
    assert "no such column: fake" in prompt[3]["content"]
