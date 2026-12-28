"""Stage 3 (Problem 2): Unsupervised chess opening clustering (KMeans vs GMM + PCA 2D) in pyspark.ml."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.clustering import GaussianMixture, KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import PCA, StandardScaler, VectorAssembler
from pyspark.sql import DataFrame, functions as F

from common import (
    CLUSTER_FEATURE_COLS,
    build_spark,
    clean_num,
    dir_size_mb,
    get_mode_paths,
    load_or_build_clean_df,
    parse_common_args,
    update_experiment_config,
    vector_to_array,
    write_json,
)

K_RANGE = list(range(2, 9))  # k = 2..8
KMEANS_MAX_ITER = 50
GMM_MAX_ITER = 100


def aggregate_openings(clean_df: DataFrame, min_games: int) -> tuple[DataFrame, int]:
    """Aggregate game-level records into opening-level profiles in Spark (single aggregation pass)."""
    agg_df = (
        clean_df.groupBy("ECO", "Opening")
        .agg(
            F.count(F.lit(1)).alias("total_games"),
            F.avg("avg_elo").alias("avg_elo"),
            F.coalesce(F.stddev_samp("avg_elo"), F.lit(0.0)).alias("std_elo"),
            F.avg(F.col("num_moves").cast("double")).alias("avg_moves"),
            F.coalesce(F.stddev_samp(F.col("num_moves").cast("double")), F.lit(0.0)).alias("std_moves"),
            F.avg(F.when(F.col("Result") == "1-0", F.lit(1.0)).otherwise(F.lit(0.0))).alias("white_win_rate"),
            F.avg(F.when(F.col("Result") == "1/2-1/2", F.lit(1.0)).otherwise(F.lit(0.0))).alias("draw_rate"),
            F.avg(F.when(F.lower(F.col("Termination")).contains("time"), F.lit(1.0)).otherwise(F.lit(0.0))).alias(
                "time_forfeit_rate"
            ),
            F.avg(F.when(F.col("time_category") == "Bullet", F.lit(1.0)).otherwise(F.lit(0.0))).alias("bullet_share"),
            F.avg(F.when(F.col("time_category") == "Classical", F.lit(1.0)).otherwise(F.lit(0.0))).alias(
                "classical_share"
            ),
        )
        .withColumn("eco_volume", F.substring(F.col("ECO"), 1, 1))
        .persist(StorageLevel.MEMORY_AND_DISK)
    )

    try:
        used_min_games = min_games
        cnt = int(agg_df.filter(F.col("total_games") >= F.lit(used_min_games)).count())
        if cnt < 16 and used_min_games > 5:
            used_min_games = 5
        filtered = agg_df.filter(F.col("total_games") >= F.lit(used_min_games)).persist(
            StorageLevel.MEMORY_AND_DISK
        )
        # Materialize filtered before releasing agg_df so the game-level groupBy never re-executes
        filtered.count()
        return filtered, used_min_games
    finally:
        agg_df.unpersist()


def _safe_silhouette(evaluator: ClusteringEvaluator, pred_df: DataFrame) -> float | None:
    distinct_k = pred_df.select("prediction").distinct().count()
    if distinct_k < 2:
        return None
    try:
        return float(evaluator.evaluate(pred_df))
    except Exception:
        return None


def summarize_clusters(points: list[dict], cluster_field: str) -> tuple[list[dict], list[dict]]:
    """Build cluster profile summaries and ECO-volume crosstab from opening-level records."""
    grouped: dict[int, list[dict]] = {}
    for p in points:
        cid = int(p[cluster_field])
        grouped.setdefault(cid, []).append(p)

    profiles = []
    eco_crosstab = []
    for cid in sorted(grouped.keys()):
        rows = grouped[cid]
        n_openings = len(rows)
        total_games = sum(int(r["total_games"]) for r in rows)

        def mean_of(col: str, digits: int = 4) -> float:
            vals = [float(r[col]) for r in rows if r.get(col) is not None]
            return clean_num(sum(vals) / len(vals), digits) if vals else 0.0

        eco_counts: dict[str, int] = {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0}
        for r in rows:
            vol = str(r.get("eco_volume", ""))
            if vol in eco_counts:
                eco_counts[vol] += 1

        for vol, cnt in eco_counts.items():
            eco_crosstab.append(
                {
                    "cluster": cid,
                    "eco_volume": vol,
                    "openings_count": cnt,
                    "share_pct": clean_num((cnt / n_openings) * 100.0, 2) if n_openings > 0 else 0.0,
                }
            )

        top_examples = sorted(rows, key=lambda r: int(r["total_games"]), reverse=True)[:5]
        profiles.append(
            {
                "cluster": cid,
                "openings_count": n_openings,
                "total_games": total_games,
                "avg_elo": mean_of("avg_elo", 1),
                "std_elo": mean_of("std_elo", 1),
                "avg_moves": mean_of("avg_moves", 2),
                "std_moves": mean_of("std_moves", 2),
                "white_win_rate": mean_of("white_win_rate", 4),
                "draw_rate": mean_of("draw_rate", 4),
                "time_forfeit_rate": mean_of("time_forfeit_rate", 4),
                "bullet_share": mean_of("bullet_share", 4),
                "classical_share": mean_of("classical_share", 4),
                "dominant_eco": max(eco_counts.items(), key=lambda kv: kv[1])[0],
                "top_openings": [
                    {
                        "eco": r["eco"],
                        "opening": r["opening"],
                        "total_games": int(r["total_games"]),
                        "avg_elo": r["avg_elo"],
                        "avg_moves": r["avg_moves"],
                        "white_win_rate": r["white_win_rate"],
                        "draw_rate": r["draw_rate"],
                    }
                    for r in top_examples
                ],
            }
        )
    return profiles, eco_crosstab


def main():
    args = parse_common_args("Stage 3 (Problem 2): Chess opening clustering (KMeans vs GMM + PCA)")
    t_start = time.perf_counter()

    spark = build_spark(f"Projekt2-Problem2-Cluster-{args.mode}", args.shuffle_partitions)
    paths = get_mode_paths(args.mode)

    try:
        clean_df, source_desc = load_or_build_clean_df(
            spark, mode=args.mode, sample_rows=args.sample_rows, seed=args.seed
        )
        min_games_target = 100 if args.mode == "full" else 15

        openings_df, used_min_games = aggregate_openings(clean_df, min_games=min_games_target)

        try:
            openings_count = int(openings_df.count())
            total_games_covered = int(openings_df.agg(F.sum("total_games")).head()[0] or 0)
            print(
                f"[Problem 2] Zagregowano {openings_count:,} otwarc "
                f"(prog total_games >= {used_min_games}, lacznie {total_games_covered:,} partii)."
            )

            # Save opening sample for Stage 4 model reload verification
            openings_df.limit(100).write.mode("overwrite").parquet(str(paths["cluster_verify_sample"]))

            # Dedicated preprocessing pipeline: VectorAssembler + StandardScaler
            assembler = VectorAssembler(
                inputCols=CLUSTER_FEATURE_COLS,
                outputCol="raw_features",
                handleInvalid="skip",
            )
            scaler = StandardScaler(
                inputCol="raw_features",
                outputCol="features",
                withMean=True,
                withStd=True,
            )
            prep_pipeline = Pipeline(stages=[assembler, scaler])
            prep_model = prep_pipeline.fit(openings_df)
            scaled_df = prep_model.transform(openings_df).persist(StorageLevel.MEMORY_AND_DISK)

            evaluator = ClusteringEvaluator(
                featuresCol="features",
                predictionCol="prediction",
                metricName="silhouette",
                distanceMeasure="squaredEuclidean",
            )

            kmeans_scan = []
            gmm_scan = []
            best_km_k = 2
            best_km_sil = -2.0
            best_gmm_k = 2
            best_gmm_sil = -2.0
            best_gmm_bic_k = 2
            best_gmm_bic = float("inf")
            n_features = len(CLUSTER_FEATURE_COLS)
            ln_n = math.log(max(openings_count, 2))

            try:
                for k in K_RANGE:
                    if k >= openings_count:
                        break

                    # --- KMeans ---
                    t_k0 = time.perf_counter()
                    km = KMeans(
                        featuresCol="features",
                        predictionCol="prediction",
                        k=k,
                        seed=args.seed,
                        maxIter=KMEANS_MAX_ITER,
                    )
                    km_model = km.fit(scaled_df)
                    km_pred = km_model.transform(scaled_df)
                    km_sil = _safe_silhouette(evaluator, km_pred)
                    km_wssse = float(km_model.summary.trainingCost)
                    km_elapsed = round(time.perf_counter() - t_k0, 2)
                    kmeans_scan.append(
                        {
                            "algorithm": "KMeans",
                            "k": k,
                            "silhouette": clean_num(km_sil, 6),
                            "wssse": clean_num(km_wssse, 4),
                            "log_likelihood": None,
                            "elapsed_seconds": km_elapsed,
                            "status": "OK",
                        }
                    )
                    if km_sil is not None and km_sil > best_km_sil:
                        best_km_sil = km_sil
                        best_km_k = k

                    # --- Gaussian Mixture Model (GMM) ---
                    t_g0 = time.perf_counter()
                    try:
                        gmm = GaussianMixture(
                            featuresCol="features",
                            predictionCol="prediction",
                            probabilityCol="probability",
                            k=k,
                            seed=args.seed,
                            maxIter=GMM_MAX_ITER,
                        )
                        gmm_model = gmm.fit(scaled_df)
                        gmm_pred = gmm_model.transform(scaled_df)
                        gmm_sil = _safe_silhouette(evaluator, gmm_pred)
                        gmm_ll = float(gmm_model.summary.logLikelihood)
                        # Full-covariance GMM free parameters: k*(d + d*(d+1)/2) + (k - 1)
                        n_params = k * (n_features + (n_features * (n_features + 1)) // 2) + (k - 1)
                        gmm_bic = -2.0 * gmm_ll + float(n_params) * ln_n
                        gmm_elapsed = round(time.perf_counter() - t_g0, 2)
                        gmm_scan.append(
                            {
                                "algorithm": "GaussianMixture",
                                "k": k,
                                "silhouette": clean_num(gmm_sil, 6),
                                "wssse": None,
                                "log_likelihood": clean_num(gmm_ll, 4),
                                "bic": clean_num(gmm_bic, 4),
                                "elapsed_seconds": gmm_elapsed,
                                "status": "OK",
                            }
                        )
                        if gmm_sil is not None and gmm_sil > best_gmm_sil:
                            best_gmm_sil = gmm_sil
                            best_gmm_k = k
                        if gmm_bic < best_gmm_bic:
                            best_gmm_bic = gmm_bic
                            best_gmm_bic_k = k
                    except Exception as exc:
                        gmm_elapsed = round(time.perf_counter() - t_g0, 2)
                        print(f"[Problem 2] Ostrzezenie GMM k={k}: {exc}")
                        gmm_scan.append(
                            {
                                "algorithm": "GaussianMixture",
                                "k": k,
                                "silhouette": None,
                                "wssse": None,
                                "log_likelihood": None,
                                "bic": None,
                                "elapsed_seconds": gmm_elapsed,
                                "status": f"ERROR: {exc}",
                            }
                        )

                print(
                    f"[Problem 2] Najlepsze KMeans: k={best_km_k} (Silhouette={best_km_sil:.4f}) | "
                    f"Najlepsze GMM: k={best_gmm_k} wg Silhouette ({best_gmm_sil:.4f}), "
                    f"k={best_gmm_bic_k} wg BIC ({best_gmm_bic:.1f})."
                )

                # Fit & save complete PipelineModel (Assembler + StandardScaler + Estimator) for best k
                best_km_pipe = Pipeline(
                    stages=[
                        VectorAssembler(inputCols=CLUSTER_FEATURE_COLS, outputCol="raw_features", handleInvalid="skip"),
                        StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
                        KMeans(featuresCol="features", predictionCol="prediction", k=best_km_k, seed=args.seed, maxIter=KMEANS_MAX_ITER),
                    ]
                )
                best_km_model = best_km_pipe.fit(openings_df)
                km_save_path = paths["models_dir"] / "cluster_kmeans"
                best_km_model.write().overwrite().save(str(km_save_path))

                best_gmm_pipe = Pipeline(
                    stages=[
                        VectorAssembler(inputCols=CLUSTER_FEATURE_COLS, outputCol="raw_features", handleInvalid="skip"),
                        StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
                        GaussianMixture(
                            featuresCol="features",
                            predictionCol="prediction",
                            probabilityCol="probability",
                            k=best_gmm_k,
                            seed=args.seed,
                            maxIter=GMM_MAX_ITER,
                        ),
                    ]
                )
                try:
                    best_gmm_model = best_gmm_pipe.fit(openings_df)
                except Exception as exc:
                    print(f"[Problem 2] Ostrzezenie przy zapisie GMM k={best_gmm_k} ({exc}) -> fallback k=2.")
                    best_gmm_k = 2
                    best_gmm_pipe = Pipeline(
                        stages=[
                            VectorAssembler(inputCols=CLUSTER_FEATURE_COLS, outputCol="raw_features", handleInvalid="skip"),
                            StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
                            GaussianMixture(
                                featuresCol="features",
                                predictionCol="prediction",
                                probabilityCol="probability",
                                k=2,
                                seed=args.seed,
                                maxIter=GMM_MAX_ITER,
                            ),
                        ]
                    )
                    best_gmm_model = best_gmm_pipe.fit(openings_df)
                gmm_save_path = paths["models_dir"] / "cluster_gmm"
                best_gmm_model.write().overwrite().save(str(gmm_save_path))

                # 2D PCA projection on scaled features for cluster visualization
                pca = PCA(k=2, inputCol="features", outputCol="pca_2d")
                pca_model = pca.fit(scaled_df)
                explained_var = [clean_num(v, 5) for v in pca_model.explainedVariance.toArray().tolist()]
                pca_df = pca_model.transform(scaled_df)

                km_assigned = best_km_model.transform(openings_df).select(
                    "ECO", "Opening", F.col("prediction").cast("int").alias("cluster_kmeans")
                )
                gmm_assigned = best_gmm_model.transform(openings_df).select(
                    "ECO", "Opening", F.col("prediction").cast("int").alias("cluster_gmm")
                )

                joined = (
                    pca_df.join(km_assigned, on=["ECO", "Opening"], how="inner")
                    .join(gmm_assigned, on=["ECO", "Opening"], how="inner")
                    .withColumn("pc1", vector_to_array(F.col("pca_2d")).getItem(0))
                    .withColumn("pc2", vector_to_array(F.col("pca_2d")).getItem(1))
                    .select(
                        "ECO",
                        "Opening",
                        "eco_volume",
                        "total_games",
                        *CLUSTER_FEATURE_COLS,
                        "cluster_kmeans",
                        "cluster_gmm",
                        "pc1",
                        "pc2",
                    )
                    .orderBy(F.desc("total_games"))
                )

                opening_points = []
                for r in joined.collect():
                    opening_points.append(
                        {
                            "eco": str(r["ECO"]),
                            "opening": str(r["Opening"]),
                            "eco_volume": str(r["eco_volume"]),
                            "total_games": int(r["total_games"]),
                            "avg_elo": clean_num(r["avg_elo"], 1),
                            "std_elo": clean_num(r["std_elo"], 1),
                            "avg_moves": clean_num(r["avg_moves"], 2),
                            "std_moves": clean_num(r["std_moves"], 2),
                            "white_win_rate": clean_num(r["white_win_rate"], 4),
                            "draw_rate": clean_num(r["draw_rate"], 4),
                            "time_forfeit_rate": clean_num(r["time_forfeit_rate"], 4),
                            "bullet_share": clean_num(r["bullet_share"], 4),
                            "classical_share": clean_num(r["classical_share"], 4),
                            "cluster_kmeans": int(r["cluster_kmeans"]),
                            "cluster_gmm": int(r["cluster_gmm"]),
                            "pc1": clean_num(r["pc1"], 5),
                            "pc2": clean_num(r["pc2"], 5),
                        }
                    )
            finally:
                scaled_df.unpersist()
        finally:
            openings_df.unpersist()

        km_profiles, km_eco_crosstab = summarize_clusters(opening_points, "cluster_kmeans")
        gmm_profiles, gmm_eco_crosstab = summarize_clusters(opening_points, "cluster_gmm")

        # Silhouette is the only criterion available for both algorithms (WSSSE is KMeans-only, BIC is GMM-only)
        kmeans_wins = best_km_sil >= best_gmm_sil
        final_solution = {
            "algorithm": "kmeans" if kmeans_wins else "gmm",
            "k": best_km_k if kmeans_wins else best_gmm_k,
            "silhouette": clean_num(best_km_sil if kmeans_wins else best_gmm_sil, 6),
            "criterion": "max silhouette (squaredEuclidean) across KMeans and GMM",
        }
        fixed_params = {"kmeans": {"maxIter": KMEANS_MAX_ITER}, "gmm": {"maxIter": GMM_MAX_ITER}}

        total_elapsed = round(time.perf_counter() - t_start, 2)
        report = {
            "mode": args.mode,
            "seed": args.seed,
            "data_source": source_desc,
            "min_games_threshold": used_min_games,
            "openings_count": openings_count,
            "total_games_covered": total_games_covered,
            "features": CLUSTER_FEATURE_COLS,
            "preprocessing": "VectorAssembler -> StandardScaler(withMean=True, withStd=True)",
            "k_range": K_RANGE,
            "fixed_params": fixed_params,
            "final_solution": final_solution,
            "kmeans": {
                "best_k": best_km_k,
                "best_silhouette": clean_num(best_km_sil, 6),
                "model_path": f"models/{args.mode}/cluster_kmeans",
                "model_size_mb": dir_size_mb(km_save_path),
                "scan": kmeans_scan,
                "cluster_profiles": km_profiles,
                "eco_crosstab": km_eco_crosstab,
            },
            "gmm": {
                "best_k": best_gmm_k,
                "best_silhouette": clean_num(best_gmm_sil, 6),
                "best_k_by_bic": best_gmm_bic_k,
                "best_bic": clean_num(best_gmm_bic, 4) if best_gmm_bic < float("inf") else None,
                "model_path": f"models/{args.mode}/cluster_gmm",
                "model_size_mb": dir_size_mb(gmm_save_path),
                "scan": gmm_scan,
                "cluster_profiles": gmm_profiles,
                "eco_crosstab": gmm_eco_crosstab,
            },
            "pca_2d": {
                "explained_variance_ratio": explained_var,
                "cumulative_explained_variance": clean_num(sum(v for v in explained_var if v is not None), 5),
                "points": opening_points,
            },
            "total_elapsed_seconds": total_elapsed,
        }
        write_json(paths["problem2_report"], report)

        update_experiment_config(
            mode=args.mode,
            spark=spark,
            args=args,
            stage_name="problem2_clustering",
            stage_payload={
                "status": "OK",
                "min_games_threshold": used_min_games,
                "openings_clustered": openings_count,
                "k_range": K_RANGE,
                "fixed_params": fixed_params,
                "final_solution": final_solution,
                "kmeans_best_k": best_km_k,
                "kmeans_best_silhouette": clean_num(best_km_sil, 6),
                "gmm_best_k": best_gmm_k,
                "gmm_best_silhouette": clean_num(best_gmm_sil, 6),
                "gmm_best_k_by_bic": best_gmm_bic_k,
                "gmm_best_bic": clean_num(best_gmm_bic, 4) if best_gmm_bic < float("inf") else None,
                "pca_2d_explained_variance": explained_var,
                "elapsed_seconds": total_elapsed,
            },
        )
        print(f"[Problem 2] Zapisano raport: {paths['problem2_report']} (czas calkowity: {total_elapsed:.1f} s).")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
