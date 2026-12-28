import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Local project directories
DEFAULT_RAW_DATA_DIR = PROJECT_ROOT / "lichess_data"
OUTPUT_DIR = PROJECT_ROOT / "output"
MODELS_DIR = PROJECT_ROOT / "models"
SPARK_JOBS_DIR = PROJECT_ROOT / "spark_jobs"
DOCKER_COMPOSE_FILE = PROJECT_ROOT / "docker-compose.yml"

# Dataset scope (Jul-Dec 2015, 34 Parquet shards, 7.20 GB Parquet, 19,079,035 games)
HF_REPO_ID = "Lichess/standard-chess-games"
SELECTED_MONTHS = [
    "month=07",
    "month=08",
    "month=09",
    "month=10",
    "month=11",
    "month=12",
]
SAMPLE_MONTH = SELECTED_MONTHS[0]

# Docker / Apache Spark settings
SPARK_CONTAINER_NAME = os.getenv("SPARK_CONTAINER_NAME", "projekt2_spark").strip() or "projekt2_spark"
SPARK_UI_PORT = int(os.getenv("SPARK_UI_PORT", "4040"))
SPARK_MASTER = os.getenv("SPARK_MASTER", "local[*]").strip() or "local[*]"
SPARK_DRIVER_MEMORY = os.getenv("SPARK_DRIVER_MEMORY", "8g").strip() or "8g"
SPARK_SHUFFLE_PARTITIONS = int(os.getenv("SPARK_SHUFFLE_PARTITIONS", "64"))

# Reproducibility and sample mode settings
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "142949143032"))
SAMPLE_ROWS = int(os.getenv("SAMPLE_ROWS", "100000"))

_ENV_LICHESS_DATA_DIR = os.getenv("LICHESS_DATA_DIR", "./lichess_data").strip() or "./lichess_data"


def resolve_data_dir() -> Path:
    """Resolve raw Parquet data directory strictly from LICHESS_DATA_DIR in .env (default: ./lichess_data)."""
    candidate = Path(_ENV_LICHESS_DATA_DIR)
    if not candidate.is_absolute():
        candidate = (PROJECT_ROOT / candidate).resolve()
    return candidate.resolve()


def is_external_data_dir(data_dir: Path) -> bool:
    """Return True when LICHESS_DATA_DIR points outside this project directory."""
    try:
        data_dir.resolve().relative_to(PROJECT_ROOT.resolve())
        return False
    except ValueError:
        return True
