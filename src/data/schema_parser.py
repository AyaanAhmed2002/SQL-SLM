"""Schema Extraction and Formatting: DDL + Sample Rows (Format A) and Compact (Format B)."""

from __future__ import annotations
import sqlite3
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class SchemaFormat(str, Enum):
    """Supported schema prompt representation formats."""
    DDL_WITH_SAMPLES = "ddl_with_samples"  # Format A: Full CREATE TABLE + 3 sample rows
    COMPACT = "compact"                    # Format B: table(col1 [PK], col2 [FK -> ref.col])


class SQLiteSchemaParser:
    """Extracts schema, foreign keys, and sample rows directly from SQLite files."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path).resolve()
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found: {self.db_path}")

    def _get_connection(self) -> sqlite3.Connection:
        abs_path = str(self.db_path).replace("\\", "/")
        uri = f"file:///{abs_path}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.text_factory = lambda b: b.decode(errors="ignore") if isinstance(b, bytes) else str(b)
        return conn

    def get_tables(self) -> List[str]:
        """Fetch list of user table names, excluding sqlite internal tables."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
            )
            tables = [row[0] for row in cursor.fetchall()]
            return sorted(tables)
        finally:
            conn.close()

    def get_table_ddl(self, table_name: str) -> str:
        """Fetch the original CREATE TABLE statement from sqlite_master."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name = ?;",
                (table_name,),
            )
            row = cursor.fetchone()
            if row and row[0]:
                return row[0].strip()
            return f"CREATE TABLE {table_name} ();"
        finally:
            conn.close()

    def get_table_info(self, table_name: str) -> List[Dict[str, Any]]:
        """Fetch column names, types, and primary key status."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(f"PRAGMA table_info(`{table_name}`);")
            columns = []
            for cid, name, col_type, notnull, dflt_value, pk in cursor.fetchall():
                columns.append({
                    "cid": cid,
                    "name": name,
                    "type": col_type.upper() if col_type else "TEXT",
                    "notnull": bool(notnull),
                    "primary_key": bool(pk),
                })
            return columns
        finally:
            conn.close()

    def get_foreign_keys(self, table_name: str) -> List[Dict[str, str]]:
        """Fetch foreign key constraints for table."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(f"PRAGMA foreign_key_list(`{table_name}`);")
            fks = []
            for _, _, ref_table, from_col, to_col, _, _, _ in cursor.fetchall():
                fks.append({
                    "from_col": from_col,
                    "to_table": ref_table,
                    "to_col": to_col,
                })
            return fks
        finally:
            conn.close()

    def get_sample_rows(self, table_name: str, limit: int = 3) -> Tuple[List[str], List[Tuple[Any, ...]]]:
        """Fetch up to N sample rows from table."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(f"SELECT * FROM `{table_name}` LIMIT {limit};")
            columns = [col[0] for col in cursor.description] if cursor.description else []
            rows = cursor.fetchall()
            return columns, rows
        except Exception:
            return [], []
        finally:
            conn.close()

    def format_ddl_with_samples(self, sample_limit: int = 3) -> str:
        """Format A: Detailed DDL with primary/foreign keys and sample rows."""
        tables = self.get_tables()
        ddl_parts: List[str] = []

        for tbl in tables:
            ddl = self.get_table_ddl(tbl)
            cols, rows = self.get_sample_rows(tbl, limit=sample_limit)
            
            section = [f"/* Table: {tbl} */", ddl.rstrip(";") + ";"]
            if rows:
                section.append(f"/* {len(rows)} sample rows from {tbl}:")
                section.append(f"Columns: ({', '.join(cols)})")
                for r in rows:
                    # Truncate long strings for compact display
                    formatted_row = tuple(
                        (str(x)[:40] + "...") if isinstance(x, str) and len(str(x)) > 40 else x
                        for x in r
                    )
                    section.append(f"  {formatted_row}")
                section.append("*/")
            ddl_parts.append("\n".join(section))

        return "\n\n".join(ddl_parts)

    def format_compact_schema(self) -> str:
        """Format B: Compact token-efficient schema representation."""
        tables = self.get_tables()
        lines: List[str] = []

        for tbl in tables:
            cols = self.get_table_info(tbl)
            fks = self.get_foreign_keys(tbl)
            fk_map = {fk["from_col"]: f" -> {fk['to_table']}.{fk['to_col']}" for fk in fks}

            col_strs = []
            for c in cols:
                parts = [c["name"]]
                tags = []
                if c["primary_key"]:
                    tags.append("PK")
                if c["name"] in fk_map:
                    tags.append(f"FK{fk_map[c['name']]}")
                if tags:
                    parts.append(f"[{', '.join(tags)}]")
                col_strs.append(" ".join(parts))

            lines.append(f"{tbl}: ({', '.join(col_strs)})")

        return "\n".join(lines)

    def get_formatted_schema(self, format_type: SchemaFormat = SchemaFormat.DDL_WITH_SAMPLES) -> str:
        """Get schema string according to selected format."""
        if format_type == SchemaFormat.DDL_WITH_SAMPLES:
            return self.format_ddl_with_samples()
        elif format_type == SchemaFormat.COMPACT:
            return self.format_compact_schema()
        else:
            raise ValueError(f"Unknown schema format: {format_type}")
