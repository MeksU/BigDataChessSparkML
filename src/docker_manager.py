import os
import subprocess
import time
from pathlib import Path

from src.config import (
    DOCKER_COMPOSE_FILE,
    MODELS_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
    SPARK_CONTAINER_NAME,
    resolve_data_dir,
)


def _compose_env(data_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["HOST_LICHESS_DATA_DIR"] = str(data_dir.resolve())
    return env


def _compose_base_cmd() -> list[str]:
    cmd = ["docker", "compose", "-f", str(DOCKER_COMPOSE_FILE)]
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        cmd.extend(["--env-file", str(env_file)])
    return cmd


def _ensure_docker_daemon() -> None:
    proc = subprocess.run(
        ["docker", "info"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "Docker nie odpowiada. Upewnij sie, ze Docker Desktop jest uruchomiony.\n"
            + (proc.stderr or proc.stdout or "")
        )


def get_container_status() -> dict:
    """Return status information for the Apache Spark Docker container."""
    proc = subprocess.run(
        ["docker", "ps", "-a", "--filter", f"name=^{SPARK_CONTAINER_NAME}$", "--format", "{{.Status}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {"docker_ok": False, "running": False, "status": "Docker niedostepny"}
    status = proc.stdout.strip()
    if not status:
        return {"docker_ok": True, "running": False, "status": "Brak kontenera"}
    return {
        "docker_ok": True,
        "running": status.lower().startswith("up"),
        "status": status,
    }


def _wait_for_spark_ready(timeout_s: int = 60) -> None:
    deadline = time.time() + timeout_s
    last_err = ""
    check_code = (
        "import glob, os, sys, numpy; "
        "assert os.path.exists('/opt/spark/bin/spark-submit'); "
        "sys.path[:0] = ['/opt/spark/python'] + glob.glob('/opt/spark/python/lib/py4j*.zip'); "
        "import pyspark; "
        "print(pyspark.__version__, numpy.__version__)"
    )
    while time.time() < deadline:
        proc = subprocess.run(
            [
                "docker",
                "exec",
                SPARK_CONTAINER_NAME,
                "python3",
                "-c",
                check_code,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return
        last_err = (proc.stderr or proc.stdout or "").strip()
        time.sleep(2)
    raise TimeoutError(f"Kontener Apache Spark nie osiagnal gotowosci: {last_err}")


def ensure_spark_running(data_dir: Path | None = None, build: bool = False) -> None:
    """Idempotently build (if needed) and start the single Apache Spark container."""
    _ensure_docker_daemon()

    target_data_dir = (data_dir or resolve_data_dir()).resolve()
    target_data_dir.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    cmd = _compose_base_cmd() + ["up", "-d"]
    if build:
        cmd.append("--build")

    print(f"[Docker] Uruchamiam kontener Apache Spark ({SPARK_CONTAINER_NAME}) z danymi: {target_data_dir}")
    subprocess.run(cmd, env=_compose_env(target_data_dir), check=True)

    _wait_for_spark_ready()
    print(f"[Docker] Kontener Apache Spark ({SPARK_CONTAINER_NAME}) jest gotowy.")


def stop_spark_container(remove_volumes: bool = False) -> None:
    """Stop and remove the Spark container via docker compose down."""
    cmd = _compose_base_cmd() + ["down", "--remove-orphans"]
    if remove_volumes:
        cmd.append("-v")
    subprocess.run(cmd, env=_compose_env(resolve_data_dir()), check=False)
