"""Stage 1: Spark DataFrame data cleaning, deduplication, EDA, correlations, and Chi-Square test."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from pyspark import StorageLevel
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.stat import ChiSquareTest, Correlation
from pyspark.sql import functions as F

from common import (
    build_clean_dataframe,
    build_spark,
    clean_num,
    get_mode_paths,
    parse_common_args,
    prepare_validated_frame,
    read_raw_parquet,
    update_experiment_config,
    write_json,
)

NUMERIC_STATS_COLS = [
    "WhiteElo",
    "BlackElo",
    "avg_elo",
    "elo_diff",
    "num_moves",
    "base_time",
    "increment",
    "estimated_duration",
]

CORR_COLS = [
    "WhiteElo",
    "BlackElo",
    "avg_elo",
    "elo_diff",
    "num_moves",
    "estimated_duration",
    "white_score",
]

CHI_CAT_STRING_COLS = ["time_category", "eco_volume", "day_of_week", "elo_bucket"]
CHI_CAT_BIN_COLS = ["is_tournament", "white_has_title", "black_has_title"]

# Max rows for Spearman rank correlation (global sort of 7 columns in Spark ML)
# Pearson is ALWAYS computed on 100% of cleaned records.
SPEARMAN_MAX_ROWS = 1_000_000


def compute_descriptive_stats(clean_df) -> list[dict]:
    agg_exprs = []
    for col_name in NUMERIC_STATS_COLS:
        c = F.col(col_name).cast("double")
        agg_exprs.extend(
            [
                F.count(c).alias(f"{col_name}__count"),
                F.mean(c).alias(f"{col_name}__mean"),
                F.stddev_samp(c).alias(f"{col_name}__std"),
                F.min(c).alias(f"{col_name}__min"),
                F.max(c).alias(f"{col_name}__max"),
            ]
        )

    basic_row = clean_df.agg(*agg_exprs).head().asDict()
    quantiles_all = clean_df.select(*[F.col(c).cast("double").alias(c) for c in NUMERIC_STATS_COLS]).approxQuantile(
        NUMERIC_STATS_COLS, [0.25, 0.50, 0.75, 0.95], 0.001
    )

    stats = []
    for col_name, qs in zip(NUMERIC_STATS_COLS, quantiles_all):
        q25, q50, q75, q95 = (qs if len(qs) == 4 else [None, None, None, None])
        stats.append(
            {
                "column": col_name,
                "count": int(basic_row.get(f"{col_name}__count") or 0),
                "mean": clean_num(basic_row.get(f"{col_name}__mean"), 3),
                "std": clean_num(basic_row.get(f"{col_name}__std"), 3),
                "min": clean_num(basic_row.get(f"{col_name}__min"), 3),
                "q25": clean_num(q25, 3),
                "median": clean_num(q50, 3),
                "q75": clean_num(q75, 3),
                "p95": clean_num(q95, 3),
                "max": clean_num(basic_row.get(f"{col_name}__max"), 3),
            }
        )
    return stats


def compute_distributions(clean_df) -> dict:
    # 1. avg_elo histogram (100-pt bins from <1000 to 2400+)
    elo_bin_expr = (
        F.when(F.col("avg_elo") < 1000, F.lit(900))
        .when(F.col("avg_elo") >= 2400, F.lit(2400))
        .otherwise((F.floor(F.col("avg_elo") / 100) * 100).cast("int"))
    )
    elo_hist_rows = (
        clean_df.withColumn("elo_bin", elo_bin_expr)
        .groupBy("elo_bin")
        .count()
        .orderBy("elo_bin")
        .collect()
    )
    elo_hist = []
    for r in elo_hist_rows:
        b = int(r["elo_bin"])
        lbl = "<1000" if b == 900 else ("2400+" if b == 2400 else f"{b}-{b + 99}")
        elo_hist.append({"bin_order": b, "label": lbl, "count": int(r["count"])})

    # 2. elo_diff histogram (50-pt bins in [-500, +500), symmetric tails)
    diff_bin_expr = (
        F.when(F.col("elo_diff") < -500, F.lit(-550))
        .when(F.col("elo_diff") >= 500, F.lit(500))
        .otherwise((F.floor(F.col("elo_diff") / 50) * 50).cast("int"))
    )
    diff_hist_rows = (
        clean_df.withColumn("diff_bin", diff_bin_expr)
        .groupBy("diff_bin")
        .count()
        .orderBy("diff_bin")
        .collect()
    )
    elo_diff_hist = []
    for r in diff_hist_rows:
        b = int(r["diff_bin"])
        if b == -550:
            lbl = "<-500"
        elif b == 500:
            lbl = ">=+500"
        else:
            lbl = f"{b:+d}..{b + 49:+d}"
        elo_diff_hist.append({"bin_order": b, "label": lbl, "count": int(r["count"])})

    # 3. num_moves histogram (5-move bins up to 100+; first bin is 1-4 since num_moves > 0)
    moves_bin_expr = (
        F.when(F.col("num_moves") >= 100, F.lit(100))
        .otherwise((F.floor(F.col("num_moves") / 5) * 5).cast("int"))
    )
    moves_hist_rows = (
        clean_df.withColumn("moves_bin", moves_bin_expr)
        .groupBy("moves_bin")
        .count()
        .orderBy("moves_bin")
        .collect()
    )
    moves_hist = []
    for r in moves_hist_rows:
        b = int(r["moves_bin"])
        if b == 0:
            lbl = "1-4"
        elif b == 100:
            lbl = "100+"
        else:
            lbl = f"{b}-{b + 4}"
        moves_hist.append({"bin_order": b, "label": lbl, "count": int(r["count"])})

    # 4. Categorical counts
    def cat_counts(col_name: str, order_by_col: str | None = None) -> list[dict]:
        grp = clean_df.groupBy(col_name).count()
        grp = grp.orderBy(order_by_col) if order_by_col else grp.orderBy(F.desc("count"))
        return [{"category": str(r[col_name]), "count": int(r["count"])} for r in grp.collect()]

    time_order = {"Bullet": 1, "Blitz": 2, "Rapid": 3, "Classical": 4}
    time_dist = sorted(cat_counts("time_category"), key=lambda x: time_order.get(x["category"], 99))

    res_order = {"1-0": 1, "0-1": 2, "1/2-1/2": 3}
    result_dist = sorted(cat_counts("Result"), key=lambda x: res_order.get(x["category"], 99))

    eco_dist = cat_counts("eco_volume", order_by_col="eco_volume")
    term_dist = cat_counts("Termination")
    monthly_dist = cat_counts("year_month", order_by_col="year_month")

    return {
        "avg_elo_hist": elo_hist,
        "elo_diff_hist": elo_diff_hist,
        "num_moves_hist": moves_hist,
        "time_category": time_dist,
        "result": result_dist,
        "eco_volume": eco_dist,
        "termination": term_dist,
        "monthly_games": monthly_dist,
    }


def compute_chi_square(clean_df, total_clean_count: int) -> list[dict]:
    """Run Chi-Square independence test vs Result in a single multi-column StringIndexer pass + Cramer's V."""
    df = clean_df.select("Result", *CHI_CAT_STRING_COLS, *CHI_CAT_BIN_COLS)

    str_in_cols = CHI_CAT_STRING_COLS + ["Result"]
    str_out_cols = [f"{c}_idx" for c in CHI_CAT_STRING_COLS] + ["result_idx"]
    multi_indexer = StringIndexer(inputCols=str_in_cols, outputCols=str_out_cols, handleInvalid="skip")
    df = multi_indexer.fit(df).transform(df)

    indexed_cols = [f"{c}_idx" for c in CHI_CAT_STRING_COLS]
    for col_name in CHI_CAT_BIN_COLS:
        out_col = f"{col_name}_d"
        df = df.withColumn(out_col, F.col(col_name).cast("double"))
        indexed_cols.append(out_col)

    assembler = VectorAssembler(inputCols=indexed_cols, outputCol="chi_features", handleInvalid="skip")
    chi_vec_df = assembler.transform(df).select("chi_features", "result_idx")

    res = ChiSquareTest.test(chi_vec_df, "chi_features", "result_idx").head()
    p_values = res["pValues"].toArray().tolist()
    dofs = list(res["degreesOfFreedom"])
    statistics = res["statistics"].toArray().tolist()

    # Result has 3 classes (1-0, 0-1, 1/2-1/2) -> c - 1 = 2; for feature k categories: r - 1 = dof / 2.
    feature_names = CHI_CAT_STRING_COLS + CHI_CAT_BIN_COLS
    results = []
    for name, stat, dof, pval in zip(feature_names, statistics, dofs, p_values):
        dof_int = int(dof)
        r_minus_1 = max(1, dof_int // 2)
        min_dim = min(r_minus_1, 2)
        cramers_v = (
            math.sqrt(float(stat) / (float(total_clean_count) * float(min_dim)))
            if (stat is not None and total_clean_count > 0 and float(stat) >= 0.0)
            else None
        )
        results.append(
            {
                "feature": name,
                "target": "Result",
                "statistic": clean_num(stat, 4),
                "degrees_of_freedom": dof_int,
                "p_value": clean_num(pval, None),
                "cramers_v": clean_num(cramers_v, 5),
                "significant_005": bool(pval is not None and float(pval) < 0.05),
            }
        )
    results.sort(key=lambda x: (x["cramers_v"] if x["cramers_v"] is not None else -1.0), reverse=True)
    return results


def compute_correlations(spark, cleaned_parquet_path: Path, total_clean_count: int, seed: int) -> dict:
    """Compute Pearson on 100% of cleaned data and Spearman on up to SPEARMAN_MAX_ROWS (memory-safe for full)."""
    # Read narrow 7-column projection directly from cleaned Parquet AFTER clean_df is unpersisted
    corr_src = spark.read.parquet(str(cleaned_parquet_path)).select(
        F.col("WhiteElo").cast("double").alias("WhiteElo"),
        F.col("BlackElo").cast("double").alias("BlackElo"),
        F.col("avg_elo").cast("double").alias("avg_elo"),
        F.col("elo_diff").cast("double").alias("elo_diff"),
        F.col("num_moves").cast("double").alias("num_moves"),
        F.col("estimated_duration").cast("double").alias("estimated_duration"),
        F.when(F.col("Result") == "1-0", F.lit(1.0))
        .when(F.col("Result") == "1/2-1/2", F.lit(0.5))
        .otherwise(F.lit(0.0))
        .alias("white_score"),
    )

    assembler = VectorAssembler(inputCols=CORR_COLS, outputCol="corr_features", handleInvalid="skip")
    vec_df = assembler.transform(corr_src).select("corr_features")

    # 1. Pearson correlation: single-pass O(N) on 100% of records
    pearson_mat = Correlation.corr(vec_df, "corr_features", "pearson").head()[0].toArray()

    # 2. Spearman correlation: global sort of 7 columns -> sample to SPEARMAN_MAX_ROWS in full mode to avoid OOM
    spearman_is_sampled = total_clean_count > SPEARMAN_MAX_ROWS
    if spearman_is_sampled:
        frac = min(1.0, (SPEARMAN_MAX_ROWS * 1.02) / float(total_clean_count))
        spearman_df = (
            vec_df.sample(withReplacement=False, fraction=frac, seed=seed)
            .limit(SPEARMAN_MAX_ROWS)
            .persist(StorageLevel.MEMORY_AND_DISK)
        )
        try:
            spearman_sample_size = int(spearman_df.count())
            print(
                f"[EDA] Korelacja Spearmana na reprezentatywnej probie {spearman_sample_size:,} "
                f"z {total_clean_count:,} partii (seed={seed}); Pearson na 100% danych."
            )
            spearman_mat = Correlation.corr(spearman_df, "corr_features", "spearman").head()[0].toArray()
        finally:
            spearman_df.unpersist()
    else:
        spearman_sample_size = total_clean_count
        spearman_mat = Correlation.corr(vec_df, "corr_features", "spearman").head()[0].toArray()

    return {
        "columns": CORR_COLS,
        "pearson_rows": int(total_clean_count),
        "spearman_rows": int(spearman_sample_size),
        "spearman_is_sampled": bool(spearman_is_sampled),
        "pearson": [[clean_num(v, 4) for v in row] for row in pearson_mat.tolist()],
        "spearman": [[clean_num(v, 4) for v in row] for row in spearman_mat.tolist()],
    }


def main():
    args = parse_common_args("Stage 1: Spark DataFrame cleaning, deduplication, and EDA")
    t_start = time.perf_counter()

    spark = build_spark(f"Projekt2-EDA-{args.mode}", args.shuffle_partitions)
    paths = get_mode_paths(args.mode)

    try:
        raw_df, input_files = read_raw_parquet(
            spark, mode=args.mode, sample_rows=args.sample_rows, seed=args.seed
        )
        print(f"[EDA] Wczytano zrodlo Parquet ({len(input_files)} plikow, tryb={args.mode}).")

        # 1. Native JVM move counting + immediate movetext drop + validation flags
        validated_df = prepare_validated_frame(raw_df).persist(StorageLevel.MEMORY_AND_DISK)
        clean_df = None

        t_clean0 = time.perf_counter()
        try:
            dq = validated_df.agg(
                F.count(F.lit(1)).alias("total_raw"),
                F.sum(F.when(F.col("Site").isNull() | (F.length(F.col("Site")) == 0), 1).otherwise(0)).alias("null_site"),
                F.sum(F.when(F.col("WhiteElo").isNull() | F.col("BlackElo").isNull(), 1).otherwise(0)).alias("null_elo"),
                F.sum(F.when(F.col("Result").isNull() | (F.length(F.col("Result")) == 0), 1).otherwise(0)).alias("null_result"),
                F.sum(F.when(F.col("TimeControl").isNull() | (F.length(F.col("TimeControl")) == 0), 1).otherwise(0)).alias("null_time_control"),
                F.sum(F.when(F.col("ECO").isNull() | F.col("Opening").isNull(), 1).otherwise(0)).alias("null_eco_opening"),
                F.sum(F.when(F.col("UTCDate").isNull(), 1).otherwise(0)).alias("null_utc_date"),
                F.sum(F.when(~F.col("_valid_site"), 1).otherwise(0)).alias("invalid_site"),
                F.sum(F.when(~F.col("_valid_date"), 1).otherwise(0)).alias("invalid_date"),
                F.sum(F.when(~F.col("_valid_elo"), 1).otherwise(0)).alias("invalid_elo"),
                F.sum(F.when(~F.col("_valid_result"), 1).otherwise(0)).alias("invalid_result"),
                F.sum(F.when(~F.col("_valid_tc"), 1).otherwise(0)).alias("invalid_time_control"),
                F.sum(F.when(~F.col("_valid_opening"), 1).otherwise(0)).alias("invalid_eco_opening"),
                F.sum(F.when(~F.col("_valid_moves"), 1).otherwise(0)).alias("zero_moves"),
                F.sum(F.when(F.col("_is_valid"), 1).otherwise(0)).alias("valid_before_dedup"),
            ).head().asDict()

            # 2. Deduplicate by unique Site URL & persist clean dataset
            clean_df = build_clean_dataframe(validated_df).persist(StorageLevel.MEMORY_AND_DISK)
            valid_after_dedup = int(clean_df.count())
        finally:
            validated_df.unpersist()

        total_raw = int(dq["total_raw"] or 0)
        valid_before_dedup = int(dq["valid_before_dedup"] or 0)
        duplicates_removed = max(0, valid_before_dedup - valid_after_dedup)
        rejected_validation = max(0, total_raw - valid_before_dedup)
        retention_pct = round((valid_after_dedup / total_raw) * 100.0, 3) if total_raw > 0 else 0.0

        print(
            f"[EDA] Czyszczenie: surowe={total_raw:,}, po walidacji={valid_before_dedup:,}, "
            f"duplikaty Site={duplicates_removed:,}, finalne={valid_after_dedup:,} ({retention_pct:.2f}%)."
        )

        # Save cleaned Parquet & compute descriptive stats, distributions, Chi-Square on persisted clean_df
        try:
            clean_df.write.mode("overwrite").parquet(str(paths["cleaned_parquet"]))
            clean_elapsed = round(time.perf_counter() - t_clean0, 2)

            t_eda0 = time.perf_counter()
            descriptive_stats = compute_descriptive_stats(clean_df)
            distributions = compute_distributions(clean_df)
            chi_square = compute_chi_square(clean_df, total_clean_count=valid_after_dedup)
        finally:
            if clean_df is not None:
                clean_df.unpersist()

        # 3. Compute Pearson (100%) and Spearman (up to 1M sample in full) AFTER clean_df is unpersisted
        correlations = compute_correlations(
            spark,
            cleaned_parquet_path=paths["cleaned_parquet"],
            total_clean_count=valid_after_dedup,
            seed=args.seed,
        )
        eda_elapsed = round(time.perf_counter() - t_eda0, 2)

        total_elapsed = round(time.perf_counter() - t_start, 2)
        cleaning_report = {
            "total_raw": total_raw,
            "valid_before_dedup": valid_before_dedup,
            "rejected_validation": rejected_validation,
            "duplicates_removed": duplicates_removed,
            "final_clean": valid_after_dedup,
            "retention_pct": retention_pct,
            "missing_counts": {
                "Site": int(dq["null_site"] or 0),
                "WhiteElo_or_BlackElo": int(dq["null_elo"] or 0),
                "Result": int(dq["null_result"] or 0),
                "TimeControl": int(dq["null_time_control"] or 0),
                "ECO_or_Opening": int(dq["null_eco_opening"] or 0),
                "UTCDate": int(dq["null_utc_date"] or 0),
            },
            "rule_violations": {
                "invalid_elo_out_of_400_3500": int(dq["invalid_elo"] or 0),
                "invalid_result": int(dq["invalid_result"] or 0),
                "invalid_time_control_or_0_0": int(dq["invalid_time_control"] or 0),
                "invalid_eco_or_opening": int(dq["invalid_eco_opening"] or 0),
                "zero_moves": int(dq["zero_moves"] or 0),
                "invalid_site": int(dq["invalid_site"] or 0),
                "invalid_utc_date": int(dq["invalid_date"] or 0),
                "duplicate_site": duplicates_removed,
            },
        }

        report = {
            "mode": args.mode,
            "input_files_count": len(input_files),
            "cleaning": cleaning_report,
            "descriptive_stats": descriptive_stats,
            "distributions": distributions,
            "correlations": correlations,
            "chi_square": chi_square,
            "timings_seconds": {
                "cleaning_and_dedup": clean_elapsed,
                "eda_and_stats": eda_elapsed,
                "total": total_elapsed,
            },
        }
        write_json(paths["eda_report"], report)

        update_experiment_config(
            mode=args.mode,
            spark=spark,
            args=args,
            stage_name="eda_clean",
            stage_payload={
                "status": "OK",
                "input_files_count": len(input_files),
                "raw_records": total_raw,
                "clean_records": valid_after_dedup,
                "duplicates_removed": duplicates_removed,
                "retention_pct": retention_pct,
                "pearson_rows": correlations["pearson_rows"],
                "spearman_rows": correlations["spearman_rows"],
                "spearman_is_sampled": correlations["spearman_is_sampled"],
                "excluded_columns_on_read": ["UTCTime", "WhiteRatingDiff", "BlackRatingDiff", "White", "Black"],
                "dropped_after_move_count": ["movetext"],
                "elapsed_seconds": total_elapsed,
            },
        )
        print(f"[EDA] Zapisano raport: {paths['eda_report']} (czas calkowity: {total_elapsed:.1f} s).")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
