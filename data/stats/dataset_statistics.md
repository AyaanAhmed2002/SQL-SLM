# Spider Dataset Statistics & Integrity Report

## Benchmark & Licensing
- **Dataset:** Spider (xlangai/spider)
- **License:** CC BY-SA 4.0
- **Evaluation Paradigm:** Cross-Database Generalization (Models evaluated on schemas never seen during training).
- **Split Isolation:** 140 Training Databases vs 20 Unseen Dev Databases (**0% (strict database isolation verified)**).

---

## Split Sizes & Cleaning Accounting
| Metric | Train Split | Dev Split (Validation) |
| :--- | :--- | :--- |
| **Raw Records Parsed** | 7000 | 1034 |
| **Duplicates Dropped** | 10 | 0 |
| **Failing Gold Queries Dropped** | 0 | 0 |
| **Valid Retained Records** | **6990** | **1034** |
| **Retention Rate** | 99.86% | 100.0% |

---

## SQL Structural Feature Frequency
| Clause / Construct | Train Count (% of Train) | Dev Count (% of Dev) |
| :--- | :--- | :--- |
| **JOIN** | 2768 (39.6%) | 408 (39.46%) |
| **GROUP BY** | 1772 (25.35%) | 277 (26.79%) |
| **HAVING** | 426 (6.09%) | 79 (7.64%) |
| **ORDER BY** | 1627 (23.28%) | 237 (22.92%) |
| **Subqueries** | 1016 (14.54%) | 159 (15.38%) |
| **Aggregations** | 3264 (46.7%) | 551 (53.29%) |
