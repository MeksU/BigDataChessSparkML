import os
import re
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from src.config import (
    HF_REPO_ID,
    SAMPLE_MONTH,
    SELECTED_MONTHS,
    resolve_data_dir,
)

SHARD_TOTAL_RE = re.compile(r"-of-(\d+)\.parquet$")


def find_parquet_files_for_month(data_dir: Path, month: str) -> list[Path]:
    """Return sorted Parquet shard paths for a given month directory (e.g. 'month=07')."""
    found: list[Path] = []
    month_root = data_dir / "data" / "year=2015" / month
    if not month_root.exists():
        return found
    for root, _, files in os.walk(month_root):
        for fname in sorted(files):
            if fname.endswith(".parquet"):
                found.append(Path(root) / fname)
    found.sort()
    return found


def is_month_complete(data_dir: Path, month: str) -> bool:
    """Check whether all expected shards ('-of-0000N.parquet') exist for a month."""
    files = find_parquet_files_for_month(data_dir, month)
    if not files:
        return False
    match = SHARD_TOTAL_RE.search(files[0].name)
    if match:
        expected_total = int(match.group(1))
        return len(files) >= expected_total
    return True


def inspect_dataset(data_dir: Path | None = None) -> dict:
    """Inspect Parquet dataset completeness and disk footprint in LICHESS_DATA_DIR."""
    target_dir = (data_dir or resolve_data_dir()).resolve()
    month_counts: dict[str, int] = {}
    missing_months: list[str] = []
    all_files: list[Path] = []

    for month in SELECTED_MONTHS:
        files = find_parquet_files_for_month(target_dir, month)
        month_counts[month] = len(files)
        all_files.extend(files)
        if not is_month_complete(target_dir, month):
            missing_months.append(month)

    total_bytes = sum(f.stat().st_size for f in all_files if f.exists())
    sample_files = find_parquet_files_for_month(target_dir, SAMPLE_MONTH)

    return {
        "data_dir": str(target_dir),
        "total_files": len(all_files),
        "total_size_gb": round(total_bytes / (1024 ** 3), 2),
        "month_counts": month_counts,
        "missing_months": missing_months,
        "sample_ready": len(sample_files) >= 1,
        "full_ready": len(missing_months) == 0 and len(all_files) > 0,
    }


def _verify_parquet_readable(parquet_path: Path) -> int:
    pf = pq.ParquetFile(str(parquet_path))
    return int(pf.metadata.num_rows)


def prepare_dataset(mode: str = "full", force: bool = False) -> Path:
    """Idempotently verify or download native Lichess Parquet shards in LICHESS_DATA_DIR."""
    data_dir = resolve_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)

    if mode == "sample":
        m_files = find_parquet_files_for_month(data_dir, SAMPLE_MONTH)
        if m_files and not force:
            rows = _verify_parquet_readable(m_files[0])
            print(
                f"[Dataset] Tryb sample gotowy: {m_files[0]} "
                f"({rows:,} wierszy w shardzie; Spark odczyta probke bezposrednio z Parquet)."
            )
            return data_dir

        print(f"[Dataset] Tryb sample: pobieram 1 plik Parquet ({SAMPLE_MONTH}) z Hugging Face do {data_dir}...")
        snapshot_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            local_dir=str(data_dir),
            allow_patterns=[f"data/year=2015/{SAMPLE_MONTH}/train-00000-of-*.parquet"],
        )
        m_files = find_parquet_files_for_month(data_dir, SAMPLE_MONTH)
        if not m_files:
            raise FileNotFoundError("Nie udalo sie pobrac pliku Parquet dla trybu sample.")
        rows = _verify_parquet_readable(m_files[0])
        print(f"[Dataset] Pobrano i zweryfikowano: {m_files[0].name} ({rows:,} wierszy).")
        return data_dir

    # mode == "full"
    missing_months = [m for m in SELECTED_MONTHS if force or not is_month_complete(data_dir, m)]
    if not missing_months:
        info = inspect_dataset(data_dir)
        sample_file = find_parquet_files_for_month(data_dir, SAMPLE_MONTH)[0]
        _verify_parquet_readable(sample_file)
        print(
            f"[Dataset] Tryb full gotowy: {data_dir} "
            f"({info['total_files']} plikow Parquet, {info['total_size_gb']:.2f} GB, 6 miesiecy 2015)."
        )
        return data_dir

    patterns = [f"data/year=2015/{m}/*.parquet" for m in missing_months]
    print(f"[Dataset] Pobieram brakujace miesiace z Hugging Face ({missing_months}) do {data_dir}...")
    snapshot_download(
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        local_dir=str(data_dir),
        allow_patterns=patterns,
    )

    info = inspect_dataset(data_dir)
    if not info["full_ready"]:
        raise RuntimeError(
            f"Niekompletny zbior po pobraniu. Brakujace miesiace: {info['missing_months']}"
        )
    print(
        f"[Dataset] Kompletny zbior full gotowy: {info['total_files']} plikow Parquet "
        f"({info['total_size_gb']:.2f} GB) w {data_dir}."
    )
    return data_dir
