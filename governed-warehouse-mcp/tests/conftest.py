import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "telco.duckdb"


@pytest.fixture(scope="session")
def db_path():
    if not DB.exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "build_demo_db.py")], check=True)
    return DB
