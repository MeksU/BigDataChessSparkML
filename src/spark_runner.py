import subprocess
import time

from src.config import (
    RANDOM_SEED,
    SAMPLE_ROWS,
    SPARK_CONTAINER_NAME,
    SPARK_DRIVER_MEMORY,
    SPARK_MASTER,
    SPARK_SHUFFLE_PARTITIONS,
)


def run_spark_job(
    script_name: str,
    mode: str,
    extra_args: list[str] | None = None,
) -> float:
    """Execute a PySpark job inside the Docker container via spark-submit."""
    shuffle_parts = 8 if mode == "sample" else SPARK_SHUFFLE_PARTITIONS

    cmd = [
        "docker",
        "exec",
        SPARK_CONTAINER_NAME,
        "/opt/spark/bin/spark-submit",
        "--master",
        SPARK_MASTER,
        "--driver-memory",
        SPARK_DRIVER_MEMORY,
        "--conf",
        f"spark.sql.shuffle.partitions={shuffle_parts}",
        "--conf",
        "spark.sql.adaptive.enabled=true",
        "--conf",
        "spark.sql.parquet.int96RebaseModeInRead=CORRECTED",
        "--conf",
        "spark.sql.parquet.datetimeRebaseModeInRead=CORRECTED",
        "--conf",
        "spark.driver.maxResultSize=2g",
        "--conf",
        "spark.ui.showConsoleProgress=false",
        "--py-files",
        "/app/spark_jobs/common.py",
        f"/app/spark_jobs/{script_name}",
        "--mode",
        mode,
        "--seed",
        str(RANDOM_SEED),
        "--sample-rows",
        str(SAMPLE_ROWS),
        "--driver-memory",
        SPARK_DRIVER_MEMORY,
        "--shuffle-partitions",
        str(shuffle_parts),
    ]
    if extra_args:
        cmd.extend(extra_args)

    print(
        f"[Spark] Uruchamiam {script_name} (mode={mode}, master={SPARK_MASTER}, "
        f"driver_mem={SPARK_DRIVER_MEMORY}, shuffle_partitions={shuffle_parts})..."
    )
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=False)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Zadanie Spark {script_name} zakonczylo sie bledem (kod wyjscia: {proc.returncode})."
        )
    print(f"[Spark] Zakonczono {script_name} w {elapsed:.1f} s.")
    return elapsed
