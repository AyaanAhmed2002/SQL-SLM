"""Dataset and SQLite Database Downloader for Spider Text-to-SQL Benchmark.

Downloads:
1. Spider train_spider.json, dev.json, tables.json
2. SQLite database files for all dev evaluation databases and train databases
"""

from __future__ import annotations
import json
import os
import shutil
import urllib.request
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm


# The official 20 Spider validation/dev databases (strictly unseen during training)
SPIDER_DEV_DATABASES = [
    "battle_death",
    "car_1",
    "concert_singer",
    "course_teach",
    "cre_Doc_Template_Mgt",
    "dog_kennels",
    "employee_hire_evaluation",
    "flight_2",
    "museum_visit",
    "network_1",
    "orchestra",
    "pets_1",
    "poker_player",
    "real_estate_properties",
    "singer",
    "student_transcripts_tracking",
    "tvshow",
    "voter_1",
    "world_1",
    "wta_1",
]

HF_RAW_BASE = "https://huggingface.co/datasets/Chinastark/spider_datasets/resolve/main"


class DownloadProgressBar(tqdm):
    """tqdm progress bar hook for urllib.request."""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file_with_progress(url: str, output_path: Path) -> Path:
    """Download a remote file with a visible progress bar."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and output_path.stat().st_size > 0:
        return output_path

    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    with urllib.request.urlopen(req) as response:
        total_size = int(response.info().get("Content-Length", 0))
        with DownloadProgressBar(unit="B", unit_scale=True, miniters=1, desc=output_path.name, total=total_size) as t:
            with open(temp_path, "wb") as f_out:
                shutil.copyfileobj(response, f_out)
                t.update(output_path.stat().st_size if output_path.exists() else total_size)
    
    if temp_path.exists():
        temp_path.replace(output_path)
    return output_path


def download_spider_metadata(target_dir: str | Path = "data/raw") -> dict[str, Path]:
    """Download train_spider.json, dev.json, and tables.json."""
    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)

    files = {
        "train": "train_spider.json",
        "dev": "dev.json",
        "tables": "tables.json",
    }
    downloaded = {}

    for key, filename in files.items():
        url = f"{HF_RAW_BASE}/{filename}"
        dest = target_path / filename
        print(f"Checking/Downloading {filename}...")
        download_file_with_progress(url, dest)
        downloaded[key] = dest

    return downloaded


def download_database_sqlite(
    db_id: str,
    target_dir: str | Path = "data/databases",
) -> Path:
    """Download a specific Spider SQLite database file."""
    db_dir = Path(target_dir) / db_id
    db_dir.mkdir(parents=True, exist_ok=True)
    sqlite_file = db_dir / f"{db_id}.sqlite"

    if sqlite_file.exists() and sqlite_file.stat().st_size > 0:
        return sqlite_file

    url = f"{HF_RAW_BASE}/database/{db_id}/{db_id}.sqlite"
    try:
        download_file_with_progress(url, sqlite_file)
    except Exception as e:
        print(f"Warning: Failed downloading {db_id}.sqlite from primary URL: {e}")
        # Try alternate path without nested folder
        alt_url = f"{HF_RAW_BASE}/{db_id}.sqlite"
        try:
            download_file_with_progress(alt_url, sqlite_file)
        except Exception as e2:
            raise RuntimeError(f"Could not download database for {db_id}: {e2}")

    return sqlite_file


def download_all_dev_databases(target_dir: str | Path = "data/databases") -> List[Path]:
    """Download all 20 dev evaluation SQLite databases."""
    downloaded_paths = []
    print(f"Downloading {len(SPIDER_DEV_DATABASES)} Spider dev benchmark databases...")
    for db_id in SPIDER_DEV_DATABASES:
        p = download_database_sqlite(db_id, target_dir)
        downloaded_paths.append(p)
    print(f"All {len(downloaded_paths)} dev databases successfully downloaded and ready.")
    return downloaded_paths


if __name__ == "__main__":
    download_spider_metadata()
    download_all_dev_databases()
