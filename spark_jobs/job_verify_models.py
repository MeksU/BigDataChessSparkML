"""Stage 4: Reload every saved PipelineModel from disk via PipelineModel.load() and verify inference."""

from __future__ import annotations

import sys
import time
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

from common import (
    build_spark,
    clean_num,
    dir_size_mb,
    get_mode_paths,
    parse_common_args,
    update_experiment_config,
    vector_to_array,
    write_json,
)

EXPECTED_MODELS = [
    ("clf_logistic_regression", "classification", "Logistic Regression"),
    ("clf_random_forest", "classification", "Random Forest"),
    ("clf_gbt", "classification", "Gradient-Boosted Trees (GBT)"),
    ("cluster_kmeans", "clustering", "KMeans Clustering"),
    ("cluster_gmm", "clustering", "Gaussian Mixture Model (GMM)"),
]


def main():
    args = parse_common_args("Stage 4: Reload and verify saved PipelineModel artifacts")
    t_start = time.perf_counter()

    spark = build_spark(f"Projekt2-VerifyModels-{args.mode}", args.shuffle_partitions)
    paths = get_mode_paths(args.mode)

    try:
        clf_sample_df = (
            spark.read.parquet(str(paths["clf_verify_sample"]))
            if paths["clf_verify_sample"].exists()
            else None
        )
        cluster_sample_df = (
            spark.read.parquet(str(paths["cluster_verify_sample"]))
            if paths["cluster_verify_sample"].exists()
            else None
        )

        results = []
        all_ok = True

        for model_name, task_type, display_name in EXPECTED_MODELS:
            model_dir = paths["models_dir"] / model_name
            entry = {
                "model_name": model_name,
                "display_name": display_name,
                "task_type": task_type,
                "model_path": f"models/{args.mode}/{model_name}",
                "exists": model_dir.exists(),
                "size_mb": dir_size_mb(model_dir),
                "status": "FAILED",
                "stages": [],
                "rows_scored": 0,
                "null_predictions": 0,
                "sample_predictions": [],
                "load_and_predict_seconds": 0.0,
                "error": None,
            }

            if not model_dir.exists():
                entry["error"] = f"Brak katalogu modelu: {model_dir}"
                all_ok = False
                results.append(entry)
                print(f"[Verify] BLAD {model_name}: brak katalogu na dysku.")
                continue

            sample_df = clf_sample_df if task_type == "classification" else cluster_sample_df
            if sample_df is None:
                entry["error"] = f"Brak probki weryfikacyjnej Parquet dla zadania {task_type}."
                all_ok = False
                results.append(entry)
                print(f"[Verify] BLAD {model_name}: brak probki weryfikacyjnej.")
                continue

            t0 = time.perf_counter()
            try:
                loaded_model = PipelineModel.load(str(model_dir))
                entry["stages"] = [type(s).__name__ for s in loaded_model.stages]

                pred_df = loaded_model.transform(sample_df)
                stats_row = pred_df.agg(
                    F.count(F.lit(1)).alias("n"),
                    F.sum(F.when(F.col("prediction").isNull(), 1).otherwise(0)).alias("nulls"),
                ).head()
                n_scored = int(stats_row["n"] or 0)
                n_nulls = int(stats_row["nulls"] or 0)

                sample_preds = []
                if task_type == "classification":
                    preview = (
                        pred_df.withColumn("prob_white", vector_to_array(F.col("probability")).getItem(1))
                        .select("WhiteElo", "BlackElo", "elo_diff", "label", "prediction", "prob_white")
                        .limit(5)
                        .collect()
                    )
                    for r in preview:
                        sample_preds.append(
                            {
                                "WhiteElo": int(r["WhiteElo"]),
                                "BlackElo": int(r["BlackElo"]),
                                "elo_diff": int(r["elo_diff"]),
                                "actual_label": int(r["label"]),
                                "predicted_label": int(r["prediction"]),
                                "prob_white_win": clean_num(r["prob_white"], 4),
                            }
                        )
                else:
                    preview = (
                        pred_df.select("ECO", "Opening", "total_games", "avg_elo", "prediction")
                        .limit(5)
                        .collect()
                    )
                    for r in preview:
                        sample_preds.append(
                            {
                                "ECO": str(r["ECO"]),
                                "Opening": str(r["Opening"]),
                                "total_games": int(r["total_games"]),
                                "avg_elo": clean_num(r["avg_elo"], 1),
                                "assigned_cluster": int(r["prediction"]),
                            }
                        )

                elapsed = round(time.perf_counter() - t0, 2)
                entry["rows_scored"] = n_scored
                entry["null_predictions"] = n_nulls
                entry["sample_predictions"] = sample_preds
                entry["load_and_predict_seconds"] = elapsed
                entry["status"] = "OK" if (n_scored > 0 and n_nulls == 0) else "FAILED"
                if entry["status"] != "OK":
                    all_ok = False
                print(
                    f"[Verify] {entry['status']} {model_name}: stages={len(entry['stages'])}, "
                    f"scored={n_scored}, size={entry['size_mb']:.2f} MB, czas={elapsed:.2f} s."
                )
            except Exception as exc:
                entry["error"] = str(exc)
                entry["load_and_predict_seconds"] = round(time.perf_counter() - t0, 2)
                all_ok = False
                print(f"[Verify] BLAD {model_name}: {exc}")

            results.append(entry)

        total_elapsed = round(time.perf_counter() - t_start, 2)
        report = {
            "mode": args.mode,
            "all_ok": all_ok,
            "verified_count": sum(1 for r in results if r["status"] == "OK"),
            "expected_count": len(EXPECTED_MODELS),
            "models": results,
            "total_elapsed_seconds": total_elapsed,
        }
        write_json(paths["verify_report"], report)

        update_experiment_config(
            mode=args.mode,
            spark=spark,
            args=args,
            stage_name="verify_models",
            stage_payload={
                "status": "OK" if all_ok else "FAILED",
                "verified_count": report["verified_count"],
                "expected_count": report["expected_count"],
                "elapsed_seconds": total_elapsed,
            },
        )
        print(
            f"[Verify] Podsumowanie: {report['verified_count']}/{report['expected_count']} modeli OK "
            f"(raport: {paths['verify_report']})."
        )
        if not all_ok:
            sys.exit(1)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
