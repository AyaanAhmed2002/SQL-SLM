"""Prompt templates and Few-Shot In-Context Exemplars."""

from typing import Any, Dict, List

SYSTEM_PROMPT = (
    "You are an expert SQL engineer. Given the database schema, write a valid SQLite query "
    "to answer the user's question. Output ONLY the raw SQL query without explanation or markdown quotes."
)

# 3 curated exemplars from Spider training schemas (cross-domain)
FEW_SHOT_EXEMPLARS: List[Dict[str, str]] = [
    {
        "schema": (
            "/* Table: singer */\n"
            "CREATE TABLE singer (\n"
            "  singer_id INTEGER PRIMARY KEY,\n"
            "  name TEXT,\n"
            "  country TEXT,\n"
            "  age INTEGER\n"
            ");"
        ),
        "question": "What is the average age of singers from France?",
        "sql": "SELECT AVG(age) FROM singer WHERE country = 'France';",
    },
    {
        "schema": (
            "/* Table: stadium */\n"
            "CREATE TABLE stadium (\n"
            "  stadium_id INTEGER PRIMARY KEY,\n"
            "  location TEXT,\n"
            "  name TEXT,\n"
            "  capacity INTEGER\n"
            ");\n\n"
            "/* Table: concert */\n"
            "CREATE TABLE concert (\n"
            "  concert_id INTEGER PRIMARY KEY,\n"
            "  concert_name TEXT,\n"
            "  stadium_id INTEGER,\n"
            "  year INTEGER,\n"
            "  FOREIGN KEY (stadium_id) REFERENCES stadium(stadium_id)\n"
            ");"
        ),
        "question": "Find the stadium names and their capacities that hosted concerts in the year 2020.",
        "sql": (
            "SELECT T1.name, T1.capacity FROM stadium AS T1 "
            "JOIN concert AS T2 ON T1.stadium_id = T2.stadium_id "
            "WHERE T2.year = 2020;"
        ),
    },
    {
        "schema": (
            "/* Table: student */\n"
            "CREATE TABLE student (\n"
            "  stu_id INTEGER PRIMARY KEY,\n"
            "  last_name TEXT,\n"
            "  first_name TEXT,\n"
            "  age INTEGER,\n"
            "  sex TEXT,\n"
            "  major INTEGER,\n"
            "  advisor INTEGER\n"
            ");"
        ),
        "question": "Find the advisor ID and count of advisees for advisors with more than 3 advisees, ordered by count descending.",
        "sql": (
            "SELECT advisor, COUNT(*) FROM student "
            "GROUP BY advisor HAVING COUNT(*) > 3 "
            "ORDER BY COUNT(*) DESC;"
        ),
    },
]


def build_zero_shot_messages(schema: str, question: str) -> List[Dict[str, str]]:
    """Build messages for zero-shot prompt."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Database Schema:\n{schema}\n\nQuestion:\n{question}"},
    ]


def build_few_shot_messages(schema: str, question: str) -> List[Dict[str, str]]:
    """Build messages with 3 in-context exemplars."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    for ex in FEW_SHOT_EXEMPLARS:
        messages.append({
            "role": "user",
            "content": f"Database Schema:\n{ex['schema']}\n\nQuestion:\n{ex['question']}",
        })
        messages.append({
            "role": "assistant",
            "content": ex["sql"],
        })

    messages.append({
        "role": "user",
        "content": f"Database Schema:\n{schema}\n\nQuestion:\n{question}",
    })
    return messages
