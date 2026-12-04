"""Evaluate Base Model Zero-Shot on Spider Dev Set."""

from __future__ import annotations
import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List
from tqdm import tqdm
from src.models.loader import ModelLoader, SQLGenerator
from src.eval.evaluator import TextToSQLEvaluator
from eval.baselines.prompt_templates import build_zero_shot_messages


def run_zero_shot_baseline(
    dev_data_path: str = "data/processed/dev_format_a.jsonl",
    db_root_dir: str = "data/databases",
    output_path: str = "eval/results/base_zero_shot_results.json",
    model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    limit: int = -1,
    load_in_4bit: bool = True,
    device: str = "auto",
) -> Dict[str, Any]:
    """Run Base Model Zero-Shot evaluation."""
    os.makedirs(Path(output_path).parent, exist_ok=True)

    # 1. Load dev records
    records = []
    with open(dev_data_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    if limit > 0:
        records = records[:limit]
    print(f"Loaded {len(records)} evaluation samples for Base Model Zero-Shot baseline.")

    # 2. Load Model & Tokenizer
    tokenizer = ModelLoader.load_tokenizer(model_id)
    model = ModelLoader.load_model(
        model_id_or_path=model_id,
        load_in_4bit=load_in_4bit,
        device=device,
    )
    generator = SQLGenerator(model, tokenizer, temperature=0.0)

    # 3. Generate predictions
    eval_inputs = []
    print("Generating zero-shot SQL queries...")
    for item in tqdm(records, desc="Base Zero-Shot Inference"):
        schema = item["schema"]
        question = item["question"]
        messages = build_zero_shot_messages(schema, question)

        t0 = time.perf_counter()
        pred_sql = generator.generate(messages)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        eval_inputs.append({
            "db_id": item["db_id"],
            "question": question,
            "gold_sql": item["gold_sql"],
            "pred_sql": pred_sql,
            "difficulty": item.get("difficulty", "unknown"),
            "latency_ms": round(lat_ms, 2),
        })

    # 4. Run Execution Evaluation
    evaluator = TextToSQLEvaluator(db_root_dir=db_root_dir)
    results = evaluator.evaluate_batch(eval_inputs, show_progress=True)

    # Add metadata
    output_data = {
        "model": f"{model_id} (Zero-Shot)",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_evaluated": len(eval_inputs),
        "execution_accuracy": results["execution_accuracy"],
        "exact_match_accuracy": results["exact_match_accuracy"],
        "valid_sql_rate": results["valid_sql_rate"],
        "avg_latency_ms": results["avg_latency_ms"],
        "difficulty_breakdown": results["difficulty_breakdown"],
        "predictions": [
            {
                "db_id": r.gold_sql,
                "question": r.question,
                "gold_sql": r.gold_sql,
                "pred_sql": r.pred_sql,
                "execution_match": r.execution_match,
                "exact_match": r.exact_match,
                "valid_sql": r.valid_sql,
                "error": r.pred_error,
                "latency_ms": r.latency_ms,
            }
            for r in results["reports"]
        ]
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print(f"\nBase Zero-Shot Baseline Results saved to {output_path}")
    print(f"Execution Accuracy: {results['execution_accuracy'] * 100:.2f}%")
    print(f"Exact Match Accuracy: {results['exact_match_accuracy'] * 100:.2f}%")
    print(f"Valid SQL Rate: {results['valid_sql_rate'] * 100:.2f}%")

    return output_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Base Model Zero-Shot")
    parser.add_argument("--limit", type=int, default=50, help="Number of samples to evaluate (-1 for full set)")
    parser.add_argument("--device", type=str, default="auto", help="Execution device (cuda/cpu/auto)")
    parser.add_argument("--output", type=str, default="eval/results/base_zero_shot_results.json")
    args = parser.parse_args()

    run_zero_shot_baseline(limit=args.limit, device=args.device, output_path=args.output)
