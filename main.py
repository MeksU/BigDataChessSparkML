import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from src.config import (
    MODELS_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
    is_external_data_dir,
    resolve_data_dir,
)
from src.dataset import inspect_dataset, prepare_dataset
from src.docker_manager import ensure_spark_running, get_container_status, stop_spark_container
from src.spark_runner import run_spark_job


def _ensure_ready(mode: str, force_data: bool = False) -> Path:
    data_dir = prepare_dataset(mode=mode, force=force_data)
    ensure_spark_running(data_dir=data_dir, build=False)
    return data_dir


def cmd_prepare_data(args):
    prepare_dataset(mode=args.mode, force=args.force)


def cmd_eda(args):
    _ensure_ready(mode=args.mode)
    run_spark_job("job_eda_clean.py", mode=args.mode)


def cmd_train_clf(args):
    _ensure_ready(mode=args.mode)
    run_spark_job("job_problem1.py", mode=args.mode)


def cmd_train_cluster(args):
    _ensure_ready(mode=args.mode)
    run_spark_job("job_problem2.py", mode=args.mode)


def cmd_verify_models(args):
    _ensure_ready(mode=args.mode)
    run_spark_job("job_verify_models.py", mode=args.mode)


def cmd_run_all(args):
    """Run the entire Apache Spark analytics & ML pipeline idempotently."""
    print("============================================================")
    print(f"  START PELNEGO PIPELINE'U APACHE SPARK (tryb: {args.mode})")
    print("============================================================")

    print("\n[1/6] Przygotowanie zbioru danych Parquet (Lichess 2015)...")
    data_dir = prepare_dataset(mode=args.mode, force=False)

    print("\n[2/6] Uruchomienie kontenera Apache Spark (Docker)...")
    ensure_spark_running(data_dir=data_dir, build=False)

    print("\n[3/6] Czyszczenie, deduplikacja, EDA, korelacje i Chi-kwadrat...")
    run_spark_job("job_eda_clean.py", mode=args.mode)

    print("\n[4/6] Problem 1: Klasyfikacja wyniku partii (LR, RF, GBT + Elo baseline)...")
    run_spark_job("job_problem1.py", mode=args.mode)

    print("\n[5/6] Problem 2: Grupowanie otwarc szachowych (KMeans vs GMM + PCA)...")
    run_spark_job("job_problem2.py", mode=args.mode)

    print("\n[6/6] Weryfikacja ponownego odczytu zapisanych PipelineModel...")
    run_spark_job("job_verify_models.py", mode=args.mode)

    print("\n============================================================")
    cmd_status(args)
    print("============================================================")

    if args.dashboard:
        print("\nUruchamiam dashboard Streamlit...")
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(PROJECT_ROOT / "dashboard.py")],
            check=False,
        )


def _read_json_safe(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def cmd_status(_args):
    print("=== Status projektu Big Data 2 (Apache Spark) ===")

    # 1. Dataset status
    ds = inspect_dataset()
    print(f"\n[Dane Parquet] Katalog (LICHESS_DATA_DIR): {ds['data_dir']}")
    print(
        f"  Pliki: {ds['total_files']} ({ds['total_size_gb']:.2f} GB) | "
        f"sample_ready={ds['sample_ready']} | full_ready={ds['full_ready']}"
    )
    if ds["missing_months"]:
        print(f"  Brakujace miesiace dla full: {ds['missing_months']}")

    # 2. Docker container status
    cinfo = get_container_status()
    print(f"\n[Docker / Spark] Status: {cinfo['status']} (running={cinfo['running']})")

    # 3. Outputs & models per mode
    expected_outputs = [
        ("eda_report.json", "EDA + czyszczenie"),
        ("problem1_classification.json", "Problem 1 (Klasyfikacja)"),
        ("problem2_clustering.json", "Problem 2 (Grupowanie)"),
        ("verify_models.json", "Weryfikacja modeli"),
        ("experiment_config.json", "Konfiguracja eksperymentu"),
    ]
    expected_models = [
        "clf_logistic_regression",
        "clf_random_forest",
        "clf_gbt",
        "cluster_kmeans",
        "cluster_gmm",
    ]

    for mode in ("sample", "full"):
        out_dir = OUTPUT_DIR / mode
        mod_dir = MODELS_DIR / mode
        print(f"\n[Tryb: {mode}]")
        for fname, label in expected_outputs:
            fpath = out_dir / fname
            state = "OK" if fpath.exists() else "BRAK"
            extra = ""
            if fpath.exists() and fname == "verify_models.json":
                vdata = _read_json_safe(fpath) or {}
                extra = f" (all_ok={vdata.get('all_ok')})"
            print(f"  Wynik  {label:28s}: {state}{extra}")

        present_models = [m for m in expected_models if (mod_dir / m).exists()]
        print(
            f"  Modele PipelineModel ({len(present_models)}/{len(expected_models)}): "
            f"{', '.join(present_models) if present_models else 'BRAK'}"
        )


def _clear_directory_contents(directory: Path) -> None:
    if not directory.exists():
        return
    for child in directory.iterdir():
        if child.name == ".gitkeep":
            continue
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            try:
                child.unlink()
            except OSError:
                pass


def cmd_reset(args):
    """Reset outputs, saved models, Docker container, and optionally local raw Parquet files."""
    wipe_raw = args.with_raw_data or args.all
    data_dir = resolve_data_dir()
    external = is_external_data_dir(data_dir)

    plan = [
        "Zatrzymac i usunac kontener Dockera Apache Spark (docker compose down)",
        f"Wyczyscic katalog {OUTPUT_DIR} (raporty JSON, oczyszczony Parquet)",
        f"Wyczyscic katalog {MODELS_DIR} (zapisane PipelineModel)",
    ]
    if wipe_raw:
        if external:
            plan.append(
                f"Pominieto usuwanie danych surowych: LICHESS_DATA_DIR ({data_dir}) "
                "wskazuje na katalog poza projektem (usun recznie, jesli chcesz)"
            )
        else:
            plan.append(f"Wyczyscic katalog {data_dir} (surowe pliki Parquet z Hugging Face)")

    print("=== PLAN RESETU SRODOWISKA ===")
    for item in plan:
        print(f"  - {item}")

    if not args.yes:
        ans = input("\nCzy na pewno chcesz kontynuowac? Wpisz 'TAK', aby potwierdzic: ").strip()
        if ans.upper() != "TAK":
            print("[Reset] Anulowano.")
            return

    print("[Reset] Zatrzymuje i usuwam kontener Apache Spark...")
    stop_spark_container(remove_volumes=True)

    dirs_to_clear = [OUTPUT_DIR, MODELS_DIR]
    if wipe_raw and not external:
        dirs_to_clear.append(data_dir)

    for directory in dirs_to_clear:
        _clear_directory_contents(directory)
        print(f"[Reset] Wyczyszczono katalog: {directory}")

    print("\n[Reset] Zakonczono! Aby uruchomic projekt od zera, wpisz:")
    print("        python main.py run-all --mode sample")
    print("        python main.py run-all --mode full")


def main():
    parser = argparse.ArgumentParser(
        description="Big Data Projekt 2 — Inteligentny system analizy partii szachowych w Apache Spark (pyspark.ml)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_data = sub.add_parser("prepare-data", help="Zweryfikuj lub pobierz pliki Parquet Lichess (idempotentnie)")
    p_data.add_argument("--mode", choices=["sample", "full"], default="sample")
    p_data.add_argument("--force", action="store_true", help="Wymus ponowne pobranie lokalne z Hugging Face")
    p_data.set_defaults(func=cmd_prepare_data)

    p_eda = sub.add_parser("eda", help="Czyszczenie, deduplikacja po Site, EDA, korelacje i Chi-kwadrat (Spark)")
    p_eda.add_argument("--mode", choices=["sample", "full"], default="sample")
    p_eda.set_defaults(func=cmd_eda)

    p_clf = sub.add_parser("train-clf", help="Problem 1: Klasyfikacja wyniku partii (LR, RF, GBT + Elo baseline)")
    p_clf.add_argument("--mode", choices=["sample", "full"], default="sample")
    p_clf.set_defaults(func=cmd_train_clf)

    p_clu = sub.add_parser("train-cluster", help="Problem 2: Grupowanie otwarc szachowych (KMeans vs GMM + PCA)")
    p_clu.add_argument("--mode", choices=["sample", "full"], default="sample")
    p_clu.set_defaults(func=cmd_train_cluster)

    p_ver = sub.add_parser("verify-models", help="Ponowny odczyt zapisanych PipelineModel i test predykcji")
    p_ver.add_argument("--mode", choices=["sample", "full"], default="sample")
    p_ver.set_defaults(func=cmd_verify_models)

    p_all = sub.add_parser("run-all", help="Uruchom caly pipeline Spark od A do Z (idempotentnie)")
    p_all.add_argument("--mode", choices=["sample", "full"], default="sample")
    p_all.add_argument("--dashboard", action="store_true", help="Uruchom dashboard Streamlit po zakonczeniu")
    p_all.set_defaults(func=cmd_run_all)

    p_stat = sub.add_parser("status", help="Pokaz stan danych Parquet, kontenera Spark, wynikow i modeli")
    p_stat.set_defaults(func=cmd_status)

    p_reset = sub.add_parser("reset", help="Wyczysc wyniki, zapisane modele, kontener Spark i opcjonalnie dane lokalne")
    p_reset.add_argument("--with-raw-data", action="store_true", help="Usun rowniez lokalne pliki Parquet (lichess_data/)")
    p_reset.add_argument("--all", action="store_true", help="Pelny reset (output/, models/, kontener Spark i lokalne lichess_data/)")
    p_reset.add_argument("--yes", action="store_true", help="Pomin pytanie o potwierdzenie")
    p_reset.set_defaults(func=cmd_reset)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
