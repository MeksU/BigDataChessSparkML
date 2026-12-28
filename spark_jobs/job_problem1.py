"""Stage 2 (Problem 1): Pre-game chess match outcome classification (1-0 vs 0-1) in pyspark.ml."""

from __future__ import annotations

import sys
import time
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    GBTClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import (
    OneHotEncoder,
    StandardScaler,
    StringIndexer,
    VectorAssembler,
)
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
from pyspark.sql import DataFrame, functions as F

from common import (
    LR_NUMERIC_COLS,
    PRE_GAME_BINARY_COLS,
    PRE_GAME_CATEGORICAL_COLS,
    PRE_GAME_NUMERIC_COLS,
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

EXCLUDED_LEAKAGE_COLS = [
    "WhiteRatingDiff",
    "BlackRatingDiff",
    "Termination",
    "movetext",
    "num_moves",
]

# Non-tuned hyperparameters, saved to the reports together with the tuned grids
FIXED_PARAMS = {
    "logistic_regression": {"maxIter": 50},
    "random_forest": {"maxBins": 32},
    "gbt": {"maxBins": 32, "stepSize": 0.1},
}

FINAL_SELECTION_CRITERION = "max validation areaUnderROC (test set used only for the final evaluation)"


def compute_roc_curve_points(pred_df: DataFrame, prob_col: str = "probability", bins: int = 100) -> list[dict]:
    """Compute ROC curve points (FPR, TPR, threshold) cleanly in Spark DataFrame without collect()."""
    prob_pos = vector_to_array(F.col(prob_col)).getItem(1)
    binned = (
        pred_df.select(
            F.col("label").cast("int").alias("lbl"),
            F.least(F.lit(bins), F.greatest(F.lit(0), F.floor(prob_pos * F.lit(bins)).cast("int"))).alias("b"),
        )
        .groupBy("b")
        .agg(
            F.sum(F.when(F.col("lbl") == 1, 1).otherwise(0)).alias("pos"),
            F.sum(F.when(F.col("lbl") == 0, 1).otherwise(0)).alias("neg"),
        )
        .orderBy(F.desc("b"))
        .collect()
    )

    total_pos = sum(int(r["pos"]) for r in binned)
    total_neg = sum(int(r["neg"]) for r in binned)
    if total_pos == 0 or total_neg == 0:
        return [{"threshold": 1.0, "fpr": 0.0, "tpr": 0.0}, {"threshold": 0.0, "fpr": 1.0, "tpr": 1.0}]

    points = [{"threshold": 1.0, "fpr": 0.0, "tpr": 0.0}]
    cum_pos = 0
    cum_neg = 0
    for r in binned:
        cum_pos += int(r["pos"])
        cum_neg += int(r["neg"])
        points.append(
            {
                "threshold": round(int(r["b"]) / float(bins), 4),
                "fpr": round(cum_neg / float(total_neg), 6),
                "tpr": round(cum_pos / float(total_pos), 6),
            }
        )
    if points[-1]["fpr"] < 1.0 or points[-1]["tpr"] < 1.0:
        points.append({"threshold": 0.0, "fpr": 1.0, "tpr": 1.0})
    return points


def evaluate_predictions(pred_df: DataFrame, model_key: str, display_name: str) -> dict:
    """Evaluate binary classification predictions on the untouched test set."""
    cached_pred = pred_df.select("label", "rawPrediction", "probability", "prediction").persist(
        StorageLevel.MEMORY_AND_DISK
    )
    try:
        roc_eval = BinaryClassificationEvaluator(
            labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
        )
        pr_eval = BinaryClassificationEvaluator(
            labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR"
        )
        roc_auc = float(roc_eval.evaluate(cached_pred))
        pr_auc = float(pr_eval.evaluate(cached_pred))

        prob_pos = vector_to_array(F.col("probability")).getItem(1)
        p_clip = F.greatest(F.lit(1e-15), F.least(F.lit(1.0 - 1e-15), prob_pos))
        logloss_expr = -(
            F.col("label") * F.log(p_clip) + (F.lit(1.0) - F.col("label")) * F.log(F.lit(1.0) - p_clip)
        )

        row = cached_pred.agg(
            F.sum(F.when((F.col("label") == 1.0) & (F.col("prediction") == 1.0), 1).otherwise(0)).alias("tp"),
            F.sum(F.when((F.col("label") == 0.0) & (F.col("prediction") == 1.0), 1).otherwise(0)).alias("fp"),
            F.sum(F.when((F.col("label") == 0.0) & (F.col("prediction") == 0.0), 1).otherwise(0)).alias("tn"),
            F.sum(F.when((F.col("label") == 1.0) & (F.col("prediction") == 0.0), 1).otherwise(0)).alias("fn"),
            F.avg(logloss_expr).alias("log_loss"),
        ).head()

        tp = int(row["tp"] or 0)
        fp = int(row["fp"] or 0)
        tn = int(row["tn"] or 0)
        fn = int(row["fn"] or 0)
        total = tp + fp + tn + fn

        accuracy = (tp + tn) / total if total > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        log_loss = float(row["log_loss"]) if row["log_loss"] is not None else None

        roc_curve = compute_roc_curve_points(cached_pred, prob_col="probability", bins=100)
    finally:
        cached_pred.unpersist()

    return {
        "model_key": model_key,
        "display_name": display_name,
        "metrics": {
            "roc_auc": clean_num(roc_auc, 6),
            "pr_auc": clean_num(pr_auc, 6),
            "accuracy": clean_num(accuracy, 6),
            "f1": clean_num(f1, 6),
            "precision": clean_num(precision, 6),
            "recall": clean_num(recall, 6),
            "log_loss": clean_num(log_loss, 6),
        },
        "confusion_matrix": {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "total": total,
        },
        "roc_curve": roc_curve,
    }


def evaluate_elo_baseline(test_df: DataFrame) -> dict:
    """Compute theoretical Elo formula baseline E = 1 / (1 + 10^(-dELO/400)) on the exact test set."""
    elo_prob = F.lit(1.0) / (
        F.lit(1.0) + F.pow(F.lit(10.0), -F.col("elo_diff").cast("double") / F.lit(400.0))
    )
    elo_base = (
        test_df.select("label", "elo_diff")
        .withColumn("_elo_prob", elo_prob)
        .withColumn("_elo_prob_neg", F.lit(1.0) - F.col("_elo_prob"))
    )
    prob_asm = VectorAssembler(
        inputCols=["_elo_prob_neg", "_elo_prob"],
        outputCol="probability",
        handleInvalid="skip",
    )
    elo_pred_df = (
        prob_asm.transform(elo_base)
        .withColumn("rawPrediction", F.col("probability"))
        .withColumn("prediction", F.when(F.col("_elo_prob") >= F.lit(0.5), F.lit(1.0)).otherwise(F.lit(0.0)))
    )
    res = evaluate_predictions(elo_pred_df, "elo_baseline", "Baseline: Wzor Elo")
    res["formula"] = "E = 1 / (1 + 10^(-elo_diff / 400))"
    return res


def _extract_lr_feature_names(transformed_df: DataFrame, coef_len: int) -> list[str]:
    """Read exact assembled feature names from Spark ml_attr metadata and prettify OHE/scaled labels."""
    meta = transformed_df.schema["features"].metadata
    ml_attr = meta.get("ml_attr", {})
    attrs_dict = ml_attr.get("attrs", {})

    idx_to_name: dict[int, str] = {}
    for attr_type in ("numeric", "binary", "nominal"):
        for item in attrs_dict.get(attr_type, []):
            idx = int(item["idx"])
            raw_name = str(item.get("name", f"feature_{idx}"))
            idx_to_name[idx] = raw_name

    if len(idx_to_name) == coef_len:
        names = []
        for idx in range(coef_len):
            if idx < len(LR_NUMERIC_COLS):
                names.append(LR_NUMERIC_COLS[idx])
                continue
            raw_name = idx_to_name[idx]
            pretty = raw_name
            for cat_col in PRE_GAME_CATEGORICAL_COLS:
                prefix = f"{cat_col}_ohe_"
                if raw_name.startswith(prefix):
                    suffix = raw_name[len(prefix) :]
                    pretty = f"{cat_col}=unseen" if suffix in ("", "__unknown") else f"{cat_col}={suffix}"
                    break
            names.append(pretty)
        return names

    return [f"feature_{i}" for i in range(coef_len)]


def _extract_tree_feature_names(imp_len: int) -> list[str]:
    names = list(PRE_GAME_NUMERIC_COLS) + list(PRE_GAME_BINARY_COLS) + list(PRE_GAME_CATEGORICAL_COLS)
    if len(names) == imp_len:
        return names
    return [f"feature_{i}" for i in range(imp_len)]


def _serialize_param_grid_results(param_grid, val_metrics, model_key: str, display_name: str) -> list[dict]:
    best_idx = max(range(len(val_metrics)), key=lambda i: val_metrics[i]) if val_metrics else -1
    rows = []
    for idx, (pmap, metric) in enumerate(zip(param_grid, val_metrics)):
        params_dict = {p.name: v for p, v in pmap.items()}
        rows.append(
            {
                "config_id": idx + 1,
                "model_key": model_key,
                "display_name": display_name,
                "params": params_dict,
                "val_roc_auc": clean_num(metric, 6),
                "is_best": idx == best_idx,
            }
        )
    rows.sort(key=lambda r: (r["val_roc_auc"] if r["val_roc_auc"] is not None else -1.0), reverse=True)
    return rows


def train_and_evaluate_model(
    model_key: str,
    display_name: str,
    pipeline: Pipeline,
    param_grid: list,
    train_df: DataFrame,
    test_df: DataFrame,
    models_dir: Path,
    seed: int,
) -> tuple[dict, list[dict]]:
    print(
        f"[Problem 1] Trenuje {display_name} z TrainValidationSplit (80/20 na train, "
        f"{len(param_grid)} konfiguracji)..."
    )
    t0 = time.perf_counter()

    roc_eval = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )
    tvs = TrainValidationSplit(
        estimator=pipeline,
        estimatorParamMaps=param_grid,
        evaluator=roc_eval,
        trainRatio=0.8,
        parallelism=1,
        seed=seed,
    )
    tvs_model = tvs.fit(train_df)
    train_elapsed = round(time.perf_counter() - t0, 2)

    best_model = tvs_model.bestModel
    val_metrics = [float(m) for m in tvs_model.validationMetrics]
    tuning_rows = _serialize_param_grid_results(param_grid, val_metrics, model_key, display_name)
    best_params = next((r["params"] for r in tuning_rows if r["is_best"]), {})
    best_val_auc = max(val_metrics) if val_metrics else None

    # Save best PipelineModel idempotently
    save_path = models_dir / f"clf_{model_key}"
    best_model.write().overwrite().save(str(save_path))
    model_size_mb = dir_size_mb(save_path)

    # Evaluate on untouched test set
    t_eval0 = time.perf_counter()
    test_preds = best_model.transform(test_df)
    eval_result = evaluate_predictions(test_preds, model_key, display_name)
    eval_elapsed = round(time.perf_counter() - t_eval0, 2)

    # Extract feature importance / coefficients
    final_stage = best_model.stages[-1]
    feature_importance = []
    if hasattr(final_stage, "coefficients"):
        coefs = final_stage.coefficients.toArray().tolist()
        names = _extract_lr_feature_names(test_preds, len(coefs))
        for fname, val in zip(names, coefs):
            feature_importance.append(
                {
                    "feature": fname,
                    "value": clean_num(val, 6),
                    "abs_value": clean_num(abs(val), 6),
                    "type": "coefficient",
                }
            )
        feature_importance.sort(key=lambda x: x["abs_value"] or 0.0, reverse=True)
        eval_result["intercept"] = clean_num(float(final_stage.intercept), 6)
    elif hasattr(final_stage, "featureImportances"):
        imps = final_stage.featureImportances.toArray().tolist()
        names = _extract_tree_feature_names(len(imps))
        for fname, val in zip(names, imps):
            feature_importance.append(
                {
                    "feature": fname,
                    "value": clean_num(val, 6),
                    "abs_value": clean_num(abs(val), 6),
                    "type": "importance",
                }
            )
        feature_importance.sort(key=lambda x: x["abs_value"] or 0.0, reverse=True)

    eval_result["best_params"] = best_params
    eval_result["best_val_roc_auc"] = clean_num(best_val_auc, 6)
    eval_result["feature_importance"] = feature_importance
    eval_result["model_path"] = f"models/{models_dir.name}/clf_{model_key}"
    eval_result["model_size_mb"] = model_size_mb
    eval_result["timings_seconds"] = {
        "train_and_tuning": train_elapsed,
        "test_eval": eval_elapsed,
    }

    print(
        f"[Problem 1] {display_name}: Test ROC-AUC={eval_result['metrics']['roc_auc']:.4f}, "
        f"Acc={eval_result['metrics']['accuracy']:.4f}, F1={eval_result['metrics']['f1']:.4f}, "
        f"LogLoss={eval_result['metrics']['log_loss']:.4f} (czas: {train_elapsed:.1f}s)."
    )
    return eval_result, tuning_rows


def build_pipelines_and_grids(seed: int):
    # 1. Logistic Regression (StringIndexer + OneHotEncoder + StandardScaler on non-collinear continuous features)
    lr_indexers = [
        StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
        for c in PRE_GAME_CATEGORICAL_COLS
    ]
    lr_ohe = OneHotEncoder(
        inputCols=[f"{c}_idx" for c in PRE_GAME_CATEGORICAL_COLS],
        outputCols=[f"{c}_ohe" for c in PRE_GAME_CATEGORICAL_COLS],
        handleInvalid="keep",
        dropLast=True,
    )
    lr_num_asm = VectorAssembler(
        inputCols=LR_NUMERIC_COLS,
        outputCol="num_raw",
        handleInvalid="skip",
    )
    lr_scaler = StandardScaler(
        inputCol="num_raw",
        outputCol="num_scaled",
        withMean=True,
        withStd=True,
    )
    lr_asm = VectorAssembler(
        inputCols=["num_scaled"] + PRE_GAME_BINARY_COLS + [f"{c}_ohe" for c in PRE_GAME_CATEGORICAL_COLS],
        outputCol="features",
        handleInvalid="skip",
    )
    lr = LogisticRegression(featuresCol="features", labelCol="label", **FIXED_PARAMS["logistic_regression"])
    lr_pipe = Pipeline(stages=lr_indexers + [lr_ohe, lr_num_asm, lr_scaler, lr_asm, lr])
    lr_grid = (
        ParamGridBuilder()
        .addGrid(lr.regParam, [0.0001, 0.001, 0.01])
        .addGrid(lr.elasticNetParam, [0.0, 0.5])
        .build()
    )

    # 2. Random Forest Classifier (StringIndexer + VectorAssembler on 13 interpretable features)
    rf_indexers = [
        StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
        for c in PRE_GAME_CATEGORICAL_COLS
    ]
    rf_asm = VectorAssembler(
        inputCols=PRE_GAME_NUMERIC_COLS + PRE_GAME_BINARY_COLS + [f"{c}_idx" for c in PRE_GAME_CATEGORICAL_COLS],
        outputCol="features",
        handleInvalid="skip",
    )
    rf = RandomForestClassifier(featuresCol="features", labelCol="label", seed=seed, **FIXED_PARAMS["random_forest"])
    rf_pipe = Pipeline(stages=rf_indexers + [rf_asm, rf])
    rf_grid = (
        ParamGridBuilder()
        .addGrid(rf.numTrees, [20, 40])
        .addGrid(rf.maxDepth, [5, 8])
        .build()
    )

    # 3. Gradient-Boosted Trees Classifier (StringIndexer + VectorAssembler)
    gbt_indexers = [
        StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
        for c in PRE_GAME_CATEGORICAL_COLS
    ]
    gbt_asm = VectorAssembler(
        inputCols=PRE_GAME_NUMERIC_COLS + PRE_GAME_BINARY_COLS + [f"{c}_idx" for c in PRE_GAME_CATEGORICAL_COLS],
        outputCol="features",
        handleInvalid="skip",
    )
    gbt = GBTClassifier(featuresCol="features", labelCol="label", seed=seed, **FIXED_PARAMS["gbt"])
    gbt_pipe = Pipeline(stages=gbt_indexers + [gbt_asm, gbt])
    gbt_grid = (
        ParamGridBuilder()
        .addGrid(gbt.maxDepth, [4, 6])
        .addGrid(gbt.maxIter, [15, 30])
        .build()
    )

    return [
        ("logistic_regression", "Logistic Regression", lr_pipe, lr_grid),
        ("random_forest", "Random Forest", rf_pipe, rf_grid),
        ("gbt", "Gradient-Boosted Trees (GBT)", gbt_pipe, gbt_grid),
    ]


def main():
    args = parse_common_args("Stage 2 (Problem 1): Pre-game chess outcome classification")
    t_start = time.perf_counter()

    spark = build_spark(f"Projekt2-Problem1-Clf-{args.mode}", args.shuffle_partitions)
    paths = get_mode_paths(args.mode)

    try:
        clean_df, source_desc = load_or_build_clean_df(
            spark, mode=args.mode, sample_rows=args.sample_rows, seed=args.seed
        )

        # Problem 1 dedicated data preparation: decisive games only (1-0 vs 0-1), strictly pre-game features
        feature_select_cols = (
            ["UTCDate"] + PRE_GAME_NUMERIC_COLS + PRE_GAME_BINARY_COLS + PRE_GAME_CATEGORICAL_COLS
        )
        clf_df = (
            clean_df.filter(F.col("Result").isin("1-0", "0-1"))
            .withColumn("label", F.when(F.col("Result") == "1-0", F.lit(1.0)).otherwise(F.lit(0.0)))
            .select(*feature_select_cols, "label")
        )

        # Split train / test BEFORE any transformer fit (zero test leakage)
        if args.mode == "full":
            split_strategy = "temporal_UTCDate (train: < 2015-12-01 [Jul-Nov], test: >= 2015-12-01 [Dec])"
            train_raw = clf_df.filter(F.col("UTCDate") < F.lit("2015-12-01")).drop("UTCDate")
            test_raw = clf_df.filter(F.col("UTCDate") >= F.lit("2015-12-01")).drop("UTCDate")
            if test_raw.limit(1).count() == 0 or train_raw.limit(1).count() == 0:
                split_strategy = f"randomSplit 80/20 fallback (seed={args.seed})"
                train_raw, test_raw = clf_df.drop("UTCDate").randomSplit([0.8, 0.2], seed=args.seed)
        else:
            split_strategy = f"randomSplit 80/20 (seed={args.seed})"
            train_raw, test_raw = clf_df.drop("UTCDate").randomSplit([0.8, 0.2], seed=args.seed)

        train_df = train_raw.persist(StorageLevel.MEMORY_AND_DISK)
        test_df = test_raw.persist(StorageLevel.MEMORY_AND_DISK)

        try:
            train_stats = train_df.agg(
                F.count(F.lit(1)).alias("n"),
                F.avg("label").alias("white_win_share"),
            ).head()
            test_stats = test_df.agg(
                F.count(F.lit(1)).alias("n"),
                F.avg("label").alias("white_win_share"),
            ).head()

            train_count = int(train_stats["n"] or 0)
            test_count = int(test_stats["n"] or 0)
            print(
                f"[Problem 1] Podzial danych ({split_strategy}): "
                f"train={train_count:,} (white_win={float(train_stats['white_win_share']) * 100:.2f}%), "
                f"test={test_count:,} (white_win={float(test_stats['white_win_share']) * 100:.2f}%)."
            )

            # Save representative random test sample (mixed Elo & classes) for Stage 4 model verification
            sample_frac = min(1.0, 500.0 / float(max(test_count, 1)))
            verify_sample = test_df.sample(withReplacement=False, fraction=sample_frac, seed=args.seed).limit(100)
            if verify_sample.count() < 10:
                verify_sample = test_df.limit(100)
            verify_sample.write.mode("overwrite").parquet(str(paths["clf_verify_sample"]))

            # 1. Elo formula baseline on the exact test set
            elo_baseline = evaluate_elo_baseline(test_df)
            print(
                f"[Problem 1] Baseline Wzor Elo: Test ROC-AUC={elo_baseline['metrics']['roc_auc']:.4f}, "
                f"Acc={elo_baseline['metrics']['accuracy']:.4f}, LogLoss={elo_baseline['metrics']['log_loss']:.4f}."
            )

            # 2. Train & tune 3 distinct pyspark.ml.classification algorithms
            model_results = [elo_baseline]
            all_tuning_results = []
            for model_key, display_name, pipeline, param_grid in build_pipelines_and_grids(args.seed):
                res, tuning_rows = train_and_evaluate_model(
                    model_key=model_key,
                    display_name=display_name,
                    pipeline=pipeline,
                    param_grid=param_grid,
                    train_df=train_df,
                    test_df=test_df,
                    models_dir=paths["models_dir"],
                    seed=args.seed,
                )
                model_results.append(res)
                all_tuning_results.extend(tuning_rows)
        finally:
            train_df.unpersist()
            test_df.unpersist()

        ml_models_only = [m for m in model_results if m["model_key"] != "elo_baseline"]
        # Final model is chosen on validation ROC-AUC only; the test set must not influence the choice
        best_overall = max(ml_models_only, key=lambda m: m["best_val_roc_auc"] or 0.0)
        total_elapsed = round(time.perf_counter() - t_start, 2)

        report = {
            "mode": args.mode,
            "seed": args.seed,
            "data_source": source_desc,
            "target_definition": "label = 1.0 (Result == '1-0', White win) vs 0.0 (Result == '0-1', Black win); draws excluded",
            "split_strategy": split_strategy,
            "tuning_strategy": "TrainValidationSplit (80% sub-train / 20% validation inside train set, metric=areaUnderROC)",
            "features": {
                "scope_note": "Cechy przedmeczowe oraz wczesnodebiutowa rodzina otwarcia ECO (A-E); w LR usunieto scisla wspolliniowosc (WhiteElo/BlackElo i estimated_duration).",
                "numeric_continuous_trees": PRE_GAME_NUMERIC_COLS,
                "numeric_continuous_lr": LR_NUMERIC_COLS,
                "binary_flags": PRE_GAME_BINARY_COLS,
                "categorical": PRE_GAME_CATEGORICAL_COLS,
                "excluded_data_leakage": EXCLUDED_LEAKAGE_COLS,
            },
            "dataset_counts": {
                "train_count": train_count,
                "test_count": test_count,
                "total_decisive": train_count + test_count,
                "train_white_win_rate": clean_num(train_stats["white_win_share"], 5),
                "test_white_win_rate": clean_num(test_stats["white_win_share"], 5),
            },
            "fixed_params": FIXED_PARAMS,
            "final_selection_criterion": FINAL_SELECTION_CRITERION,
            "best_model_key": best_overall["model_key"],
            "best_model_name": best_overall["display_name"],
            "models": model_results,
            "tuning_results": all_tuning_results,
            "total_elapsed_seconds": total_elapsed,
        }
        write_json(paths["problem1_report"], report)

        update_experiment_config(
            mode=args.mode,
            spark=spark,
            args=args,
            stage_name="problem1_classification",
            stage_payload={
                "status": "OK",
                "split_strategy": split_strategy,
                "tuning_strategy": "TrainValidationSplit(trainRatio=0.8)",
                "train_count": train_count,
                "test_count": test_count,
                "models_trained": [m["model_key"] for m in ml_models_only],
                "best_model": best_overall["model_key"],
                "final_selection_criterion": FINAL_SELECTION_CRITERION,
                "best_val_roc_auc": best_overall["best_val_roc_auc"],
                "best_test_roc_auc": best_overall["metrics"]["roc_auc"],
                "elo_baseline_roc_auc": elo_baseline["metrics"]["roc_auc"],
                "param_grids_tested": len(all_tuning_results),
                "param_grids": {
                    m["model_key"]: [r["params"] for r in all_tuning_results if r["model_key"] == m["model_key"]]
                    for m in ml_models_only
                },
                "fixed_params": FIXED_PARAMS,
                "elapsed_seconds": total_elapsed,
            },
        )
        print(
            f"[Problem 1] Zapisano raport: {paths['problem1_report']} "
            f"(najlepszy model: {best_overall['display_name']}, czas: {total_elapsed:.1f} s)."
        )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
