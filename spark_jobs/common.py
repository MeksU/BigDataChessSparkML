"""Shared SparkSession builder, Parquet reader, JVM cleaning, and JSON helpers."""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import platform
import sys
from pathlib import Path

from pyspark import SparkContext
from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.column import Column, _to_java_column
from pyspark.sql.types import DateType, ShortType, StringType, StructField, StructType

DATA_MOUNT_ROOT = Path("/data")
APP_ROOT = Path("/app")
OUTPUT_ROOT = APP_ROOT / "output"
MODELS_ROOT = APP_ROOT / "models"

SELECTED_MONTHS = [
    "month=07",
    "month=08",
    "month=09",
    "month=10",
    "month=11",
    "month=12",
]
SAMPLE_MONTH = SELECTED_MONTHS[0]

# Seed used for the published results (keep in sync with RANDOM_SEED in src/config.py and .env.example)
DEFAULT_SEED = 142949143032

# Explicit Parquet schema WITHOUT UTCTime (time32[ms] causes Spark 3.5 Parquet reader issues)
# and WITHOUT post-game rating diff columns (WhiteRatingDiff, BlackRatingDiff).
# WhiteElo/BlackElo are physically int16 in Lichess Parquet -> declared as ShortType then cast to int.
RAW_PARQUET_SCHEMA = StructType(
    [
        StructField("Event", StringType(), True),
        StructField("Site", StringType(), True),
        StructField("Result", StringType(), True),
        StructField("WhiteTitle", StringType(), True),
        StructField("BlackTitle", StringType(), True),
        StructField("WhiteElo", ShortType(), True),
        StructField("BlackElo", ShortType(), True),
        StructField("UTCDate", DateType(), True),
        StructField("ECO", StringType(), True),
        StructField("Opening", StringType(), True),
        StructField("Termination", StringType(), True),
        StructField("TimeControl", StringType(), True),
        StructField("movetext", StringType(), True),
    ]
)

PRE_GAME_NUMERIC_COLS = [
    "WhiteElo",
    "BlackElo",
    "elo_diff",
    "avg_elo",
    "base_time",
    "increment",
    "estimated_duration",
]

# Non-collinear continuous subset for Logistic Regression:
# removes exact linear combinations (WhiteElo/BlackElo from elo_diff+avg_elo,
# and estimated_duration from base_time+40*increment) for clean coefficient interpretation.
LR_NUMERIC_COLS = [
    "elo_diff",
    "avg_elo",
    "base_time",
    "increment",
]

PRE_GAME_BINARY_COLS = [
    "is_tournament",
    "white_has_title",
    "black_has_title",
]

PRE_GAME_CATEGORICAL_COLS = [
    "time_category",
    "eco_volume",
    "day_of_week",
]

CLUSTER_FEATURE_COLS = [
    "avg_elo",
    "std_elo",
    "avg_moves",
    "std_moves",
    "white_win_rate",
    "draw_rate",
    "time_forfeit_rate",
    "bullet_share",
    "classical_share",
]


def parse_common_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--mode", choices=["sample", "full"], required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--sample-rows", type=int, default=100_000)
    parser.add_argument("--driver-memory", type=str, default="8g")
    parser.add_argument("--shuffle-partitions", type=int, default=48)
    return parser.parse_args()


def build_spark(app_name: str, shuffle_partitions: int) -> SparkSession:
    spark = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.parquet.int96RebaseModeInRead", "CORRECTED")
        .config("spark.sql.parquet.datetimeRebaseModeInRead", "CORRECTED")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def get_mode_paths(mode: str) -> dict[str, Path]:
    out_dir = OUTPUT_ROOT / mode
    mod_dir = MODELS_ROOT / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    mod_dir.mkdir(parents=True, exist_ok=True)
    return {
        "output_dir": out_dir,
        "models_dir": mod_dir,
        "cleaned_parquet": out_dir / "cleaned_games.parquet",
        "eda_report": out_dir / "eda_report.json",
        "problem1_report": out_dir / "problem1_classification.json",
        "problem2_report": out_dir / "problem2_clustering.json",
        "verify_report": out_dir / "verify_models.json",
        "experiment_config": out_dir / "experiment_config.json",
        "clf_verify_sample": out_dir / "clf_verify_sample.parquet",
        "cluster_verify_sample": out_dir / "cluster_verify_sample.parquet",
    }


def _find_month_parquets(month: str) -> list[str]:
    month_dir = DATA_MOUNT_ROOT / "data" / "year=2015" / month
    if not month_dir.exists():
        return []
    return sorted(str(p) for p in month_dir.rglob("*.parquet"))


def read_raw_parquet(
    spark: SparkSession, mode: str, sample_rows: int, seed: int = DEFAULT_SEED
) -> tuple[DataFrame, list[str]]:
    """Read native Lichess Parquet directly with explicit schema (excluding UTCTime)."""
    if mode == "sample":
        m_files = _find_month_parquets(SAMPLE_MONTH)
        if not m_files:
            raise FileNotFoundError(
                f"Brak plikow Parquet w /data/data/year=2015/{SAMPLE_MONTH}. "
                "Uruchom najpierw: python main.py prepare-data --mode sample"
            )
        first_file = m_files[0]
        full_shard = (
            spark.read.schema(RAW_PARQUET_SCHEMA)
            .option("recursiveFileLookup", "true")
            .parquet(first_file)
        )
        shard_count = int(full_shard.count())
        if shard_count <= sample_rows:
            df = full_shard
        else:
            frac = min(1.0, (sample_rows * 1.05) / float(shard_count))
            df = full_shard.sample(withReplacement=False, fraction=frac, seed=seed).limit(sample_rows)
        return df, [first_file]

    all_files: list[str] = []
    for month in SELECTED_MONTHS:
        all_files.extend(_find_month_parquets(month))
    if not all_files:
        raise FileNotFoundError(
            "Brak plikow Parquet w /data/data/year=2015/month=07..12. "
            "Uruchom najpierw: python main.py prepare-data --mode full"
        )
    df = (
        spark.read.schema(RAW_PARQUET_SCHEMA)
        .option("recursiveFileLookup", "true")
        .parquet(*all_files)
    )
    return df, all_files


def prepare_validated_frame(raw_df: DataFrame) -> DataFrame:
    """Compute num_moves natively in JVM, immediately drop movetext, and attach validation flags."""
    num_moves_expr = (
        F.when(
            F.col("movetext").isNull() | (F.length(F.trim(F.col("movetext"))) == 0),
            F.lit(0),
        )
        .otherwise(
            F.size(
                F.filter(
                    F.split(F.trim(F.col("movetext")), r"\s+"),
                    lambda tok: tok.rlike(r"^\d+\.$"),
                )
            )
        )
        .cast("int")
    )

    tc_trimmed = F.trim(F.col("TimeControl"))
    tc_match = tc_trimmed.rlike(r"^\d+\+\d+$")
    tc_parts = F.split(tc_trimmed, r"\+")
    base_time_expr = F.when(tc_match, tc_parts.getItem(0).cast("int"))
    inc_expr = F.when(tc_match, tc_parts.getItem(1).cast("int"))

    df = (
        raw_df.withColumn("num_moves", num_moves_expr)
        .drop("movetext")  # Drop heavy movetext immediately before any caching/shuffling
        .withColumn("WhiteElo", F.col("WhiteElo").cast("int"))
        .withColumn("BlackElo", F.col("BlackElo").cast("int"))
        .withColumn("Site", F.trim(F.col("Site")))
        .withColumn("Result", F.trim(F.col("Result")))
        .withColumn("ECO", F.trim(F.col("ECO")))
        .withColumn("Opening", F.trim(F.col("Opening")))
        .withColumn("TimeControl", tc_trimmed)
        .withColumn("Termination", F.coalesce(F.trim(F.col("Termination")), F.lit("Unknown")))
        .withColumn("base_time", base_time_expr)
        .withColumn("increment", inc_expr)
    )

    valid_site = F.col("Site").isNotNull() & (F.length(F.col("Site")) > 0)
    valid_date = F.col("UTCDate").isNotNull()
    valid_elo = (
        F.col("WhiteElo").isNotNull()
        & F.col("BlackElo").isNotNull()
        & F.col("WhiteElo").between(400, 3500)
        & F.col("BlackElo").between(400, 3500)
    )
    valid_result = F.col("Result").isin("1-0", "0-1", "1/2-1/2")
    valid_tc = (
        F.col("base_time").isNotNull()
        & F.col("increment").isNotNull()
        & (F.col("base_time") >= 0)
        & (F.col("increment") >= 0)
        & ((F.col("base_time") > 0) | (F.col("increment") > 0))
    )
    valid_opening = (
        F.col("ECO").isNotNull()
        & F.col("ECO").rlike(r"^[A-E]\d{2}$")
        & F.col("Opening").isNotNull()
        & (F.length(F.col("Opening")) > 0)
        & (F.col("Opening") != "?")
    )
    valid_moves = F.col("num_moves") > 0

    df = (
        df.withColumn("_valid_site", valid_site)
        .withColumn("_valid_date", valid_date)
        .withColumn("_valid_elo", valid_elo)
        .withColumn("_valid_result", valid_result)
        .withColumn("_valid_tc", valid_tc)
        .withColumn("_valid_opening", valid_opening)
        .withColumn("_valid_moves", valid_moves)
        .withColumn(
            "_is_valid",
            valid_site
            & valid_date
            & valid_elo
            & valid_result
            & valid_tc
            & valid_opening
            & valid_moves,
        )
    )
    return df


def build_clean_dataframe(validated_df: DataFrame) -> DataFrame:
    """Filter valid rows, deduplicate by unique Site URL, and derive base analytical columns."""
    clean = validated_df.filter(F.col("_is_valid")).dropDuplicates(["Site"])

    est_dur = (F.col("base_time") + F.lit(40) * F.col("increment")).cast("int")
    time_cat = (
        F.when(est_dur < 180, F.lit("Bullet"))
        .when(est_dur < 480, F.lit("Blitz"))
        .when(est_dur < 1500, F.lit("Rapid"))
        .otherwise(F.lit("Classical"))
    )

    avg_elo = ((F.col("WhiteElo") + F.col("BlackElo")) / F.lit(2.0)).cast("double")
    elo_bucket = (
        F.when(avg_elo < 1200, F.lit("<1200"))
        .when(avg_elo < 1400, F.lit("1200-1399"))
        .when(avg_elo < 1600, F.lit("1400-1599"))
        .when(avg_elo < 1800, F.lit("1600-1799"))
        .when(avg_elo < 2000, F.lit("1800-1999"))
        .when(avg_elo < 2200, F.lit("2000-2199"))
        .otherwise(F.lit("2200+"))
    )

    return clean.select(
        "Site",
        "UTCDate",
        F.date_format(F.col("UTCDate"), "yyyy-MM").alias("year_month"),
        F.dayofweek(F.col("UTCDate")).cast("string").alias("day_of_week"),
        "Result",
        "WhiteElo",
        "BlackElo",
        (F.col("WhiteElo") - F.col("BlackElo")).cast("int").alias("elo_diff"),
        avg_elo.alias("avg_elo"),
        elo_bucket.alias("elo_bucket"),
        "base_time",
        "increment",
        est_dur.alias("estimated_duration"),
        time_cat.alias("time_category"),
        "ECO",
        F.substring(F.col("ECO"), 1, 1).alias("eco_volume"),
        "Opening",
        "Termination",
        "num_moves",
        F.when(F.lower(F.coalesce(F.col("Event"), F.lit(""))).contains("tournament"), F.lit(1))
        .otherwise(F.lit(0))
        .cast("int")
        .alias("is_tournament"),
        F.when(F.col("WhiteTitle").isNotNull() & (F.length(F.trim(F.col("WhiteTitle"))) > 0), F.lit(1))
        .otherwise(F.lit(0))
        .cast("int")
        .alias("white_has_title"),
        F.when(F.col("BlackTitle").isNotNull() & (F.length(F.trim(F.col("BlackTitle"))) > 0), F.lit(1))
        .otherwise(F.lit(0))
        .cast("int")
        .alias("black_has_title"),
    )


def load_or_build_clean_df(
    spark: SparkSession, mode: str, sample_rows: int, seed: int = DEFAULT_SEED
) -> tuple[DataFrame, str]:
    """Load cached cleaned_games.parquet if available, else clean raw Parquet on the fly."""
    paths = get_mode_paths(mode)
    cleaned_path = paths["cleaned_parquet"]
    if cleaned_path.exists() and any(cleaned_path.rglob("*.parquet")):
        print(f"[Common] Wczytuje oczyszczony zbior Parquet: {cleaned_path}")
        return spark.read.parquet(str(cleaned_path)), str(cleaned_path)

    print("[Common] Brak zapisanego cleaned_games.parquet -> uruchamiam czyszczenie w locie...")
    raw_df, _ = read_raw_parquet(spark, mode=mode, sample_rows=sample_rows, seed=seed)
    validated_df = prepare_validated_frame(raw_df)
    return build_clean_dataframe(validated_df), "raw_on_the_fly"


def clean_num(val, digits: int | None = 6):
    """Convert numeric values safely for strict JSON (NaN/Inf -> None)."""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return int(val)
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(fval) or math.isinf(fval):
        return None
    return round(fval, digits) if digits is not None else fval


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def get_runtime_versions(spark: SparkSession) -> dict[str, str]:
    java_ver = "unknown"
    try:
        java_ver = str(spark._jvm.java.lang.System.getProperty("java.version"))
    except Exception:
        pass
    numpy_ver = "unknown"
    try:
        import numpy as np

        numpy_ver = str(np.__version__)
    except Exception:
        pass
    return {
        "spark_version": str(spark.version),
        "python_version": platform.python_version(),
        "java_version": java_ver,
        "numpy_version": numpy_ver,
        "os": f"{platform.system()} {platform.release()}",
    }


def update_experiment_config(
    mode: str,
    spark: SparkSession,
    args: argparse.Namespace,
    stage_name: str,
    stage_payload: dict,
) -> None:
    """Idempotently merge stage configuration, runtime versions, and timings into experiment_config.json."""
    cfg_path = get_mode_paths(mode)["experiment_config"]
    existing: dict = {}
    if cfg_path.exists():
        try:
            existing = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    existing["mode"] = mode
    existing["seed"] = int(args.seed)
    existing["sample_rows_limit"] = int(args.sample_rows)
    existing["spark_config"] = {
        "master": spark.sparkContext.master,
        "driver_memory": args.driver_memory,
        "shuffle_partitions": int(args.shuffle_partitions),
        "adaptive_enabled": True,
        "storage_level_used": "StorageLevel.MEMORY_AND_DISK",
    }
    existing["environment"] = get_runtime_versions(spark)
    existing["updated_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()

    stages = existing.setdefault("stages", {})
    stages[stage_name] = {
        **stage_payload,
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    write_json(cfg_path, existing)


def dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 ** 2), 3)


def vector_to_array(col, dtype: str = "float64") -> Column:
    """Invoke Spark's native JVM vector_to_array without importing pyspark.ml.functions (which requires pandas)."""
    sc = SparkContext._active_spark_context
    if sc is None:
        raise RuntimeError("Active SparkContext is required for vector_to_array.")
    return Column(
        getattr(sc._jvm, "org.apache.spark.ml.functions").vector_to_array(
            _to_java_column(col), dtype
        )
    )


def ensure_sys_path() -> None:
    jobs_dir = str(Path(__file__).resolve().parent)
    if jobs_dir not in sys.path:
        sys.path.insert(0, jobs_dir)
    if os.path.isdir("/app/spark_jobs") and "/app/spark_jobs" not in sys.path:
        sys.path.insert(0, "/app/spark_jobs")
