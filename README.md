# Big Data Projekt 2 — Inteligentny system analizy partii szachowych w Apache Spark

Aplikacja w Pythonie wykorzystująca **Apache Spark 3.5 (`Spark DataFrame` + `pyspark.ml`)** działający w jednym kontenerze Docker (`apache/spark:3.5.5-python3`) do czyszczenia, deduplikacji, analizy statystycznej (EDA, korelacje Pearsona/Spearmana, test Chi-kwadrat + V Craméra) oraz rozwiązania **dwóch odrębnych problemów uczenia maszynowego** na zbiorze partii szachowych **Lichess** (**lipiec–grudzień 2015**, 34 pliki Parquet, **7.20 GB** skompresowanego Parquet, **19 079 035 partii**).

---

## Architektura i przepływ danych

```text
[1. Dane wejściowe: Lichess/standard-chess-games (2015, Jul–Dec)]
   (natywny Parquet, 34 pliki, 7.20 GB, 19 079 035 partii — zero konwersji do TSV!)
   • katalog danych ustawiany w `.env` (`LICHESS_DATA_DIR`, domyślnie `./lichess_data`)
   • automatyczne pobieranie brakujących plików z Hugging Face i ponowne użycie lokalne
                                    │
                                    ▼ (/data:ro w kontenerze Docker)
┌─────────────────────────────────────────────────────────────────────────┐
│  1 kontener Docker: apache/spark:3.5.5-python3 (+ numpy<2.0)            │
│  spark-submit --master local[*] --driver-memory 8g                      │
│                                                                         │
│  [Etap 1] job_eda_clean.py                                              │
│     • jawny schemat Parquet bez UTCTime (time32[ms])                    │
│     • zliczanie ruchów natywnie w JVM (zero Python UDF) + drop movetext │
│     • walidacja, deduplikacja po URL Site, persist(MEMORY_AND_DISK)     │
│     • statystyki opisowe (approxQuantile), rozkłady, Pearson/Spearman,  │
│       test niezależności Chi-kwadrat                                    │
│                                                                         │
│  [Etap 2] job_problem1.py — Klasyfikacja wyniku partii (1-0 vs 0-1)     │
│     • cechy przedmeczowe i wczesnodebiutowe ECO (zero data leakage)     │
│     • split train/test przed fit (full: czasowy Jul–Nov vs Dec)         │
│     • 3 modele: LogisticRegression, RandomForest, GBT + Baseline Elo    │
│     • ParamGridBuilder + TrainValidationSplit (80/20)                   │
│     • zapis najlepszych PipelineModel -> models/<mode>/clf_*            │
│                                                                         │
│  [Etap 3] job_problem2.py — Grupowanie otwarć szachowych                │
│     • osobna agregacja po (ECO, Opening), 9 cech profilu otwarcia       │
│     • VectorAssembler + StandardScaler                                  │
│     • KMeans vs GaussianMixture (skan k=2..8, Silhouette/WSSSE/LogLik)  │
│     • projekcja 2D PCA + zapis PipelineModel -> models/<mode>/cluster_* │
│                                                                         │
│  [Etap 4] job_verify_models.py                                          │
│     • ponowny odczyt wszystkich 5 modeli przez PipelineModel.load()     │
│     • weryfikacja inferencji na próbce testowej                         │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ lekkie raporty JSON + modele
                                     ▼
            output/<mode>/*.json  &  models/<mode>/*
                                     │
                                     ▼
            Dashboard Streamlit + Plotly (dashboard.py)
```

---

## Wymagane wersje środowiska i bibliotek

### Środowisko systemowe (host)
* **System operacyjny:** Windows 10/11 (testowane na Windows 10, 32 GB RAM, SSD) / Linux / macOS
* **Python (host):** `3.10+` (zalecane `3.10`–`3.12`)
* **Docker Desktop:** `4.x+` (z obsługą `docker compose` v2; zalecane min. 10–12 GB RAM przydzielone dla WSL2/Docker przy trybie `full`)

### Środowisko Apache Spark (kontener Docker)
* **Obraz bazowy:** oficjalny `apache/spark:3.5.5-python3`
* **Apache Spark / PySpark:** `3.5.5`
* **Java (JVM w kontenerze):** OpenJDK `11` (wbudowane w obraz `apache/spark:3.5.5-python3`)
* **Python w kontenerze:** `3.8` + `numpy>=1.21.0,<2.0.0` (instalowane w `Dockerfile` na potrzeby `pyspark.ml`)

### Biblioteki Pythona po stronie hosta (`requirements.txt`)
* `huggingface_hub>=0.23.0,<2.0.0` — pobieranie brakujących plików Parquet z Hugging Face
* `pyarrow>=15.0.0,<21.0.0` — weryfikacja metadanych plików Parquet
* `pandas>=2.2.0,<3.0.0` — obsługa lekkich zagregowanych tabel w dashboardzie
* `numpy>=1.26.0,<2.3.0` — obliczenia pomocnicze po stronie dashboardu
* `python-dotenv>=1.0.0,<2.0.0` — wczytywanie opcjonalnej konfiguracji z `.env`
* `streamlit>=1.35.0,<2.0.0` — interaktywny dashboard webowy
* `plotly>=5.20.0,<7.0.0` — interaktywne wykresy

---

## Struktura projektu

```text
projekt2/
├── main.py                      # Główna aplikacja CLI (run-all, podkomendy, status, reset)
├── dashboard.py                 # Interaktywny dashboard Streamlit + Plotly (4 zakładki)
├── Dockerfile                   # Obraz oparty na apache/spark:3.5.5-python3 (+ numpy<2)
├── docker-compose.yml           # 1 kontener Apache Spark (montuje ./ oraz dane Parquet)
├── requirements.txt             # Zależności Pythona po stronie hosta
├── .env.example                 # Szablon zmiennych środowiskowych
├── .gitattributes               # Wymuszenie końców linii LF dla plików uruchamianych w kontenerze
├── .gitignore
├── src/
│   ├── config.py                # Ścieżki i konfiguracja z .env (`LICHESS_DATA_DIR`, zasoby Spark, seed)
│   ├── dataset.py               # Weryfikacja / pobranie natywnych plików Parquet (bez konwersji TSV)
│   ├── docker_manager.py        # Uruchamianie, budowanie i healthcheck kontenera Spark
│   └── spark_runner.py          # Wywołania spark-submit w kontenerze z limitami pamięci i partycji
├── spark_jobs/
│   ├── common.py                # Wspólny SparkSession, schemat Parquet (bez UTCTime), czyszczenie JVM
│   ├── job_eda_clean.py         # Czyszczenie, deduplikacja po Site, EDA, Pearson/Spearman, Chi-kwadrat
│   ├── job_problem1.py          # Problem 1: Klasyfikacja wyniku partii (LR, RF, GBT + Baseline Elo)
│   ├── job_problem2.py          # Problem 2: Grupowanie otwarć (KMeans vs GMM, k=2..8, PCA 2D)
│   └── job_verify_models.py     # Ponowny odczyt i test predykcji dla 5 zapisanych PipelineModel
├── lichess_data/                # Domyślny katalog na pobrane pliki Parquet (LICHESS_DATA_DIR)
├── output/                      # Lekkie raporty JSON i pośredni oczyszczony Parquet (sample/ oraz full/)
└── models/                      # Zapisane wytrenowane PipelineModel (sample/ oraz full/)
```

---

## Uruchomienie od zera

### 1. Przygotowanie środowiska po stronie hosta
Upewnij się, że **Docker Desktop** jest uruchomiony, a następnie w katalogu `projekt2/`:

```powershell
cd projekt2
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

*(Katalog na surowe pliki Parquet ustawiasz w `.env` przez `LICHESS_DATA_DIR` — domyślnie `./lichess_data`. Skrypt pobiera brakujące pliki z Hugging Face wyłącznie do tego katalogu, a przy kolejnych uruchomieniach korzysta z już pobranych plików w tym samym miejscu.)*

### 2. Szybkie uruchomienie próbki (`sample`, 100 000 partii, ~1–2 min)
```powershell
python main.py run-all --mode sample
```

### 3. Pełne uruchomienie (`full`, 6 miesięcy: lipiec–grudzień 2015 / 7.20 GB Parquet, 19 079 035 partii)
```powershell
python main.py run-all --mode full
```

*(Dodanie flagi `--dashboard` automatycznie otworzy dashboard po zakończeniu potoku).*

### 4. Uruchomienie interaktywnego dashboardu
```powershell
python -m streamlit run dashboard.py
```
Dashboard dostępny jest pod adresem `http://localhost:8501`. W trakcie działania zadań Spark dostępny jest również Spark Web UI pod adresem `http://localhost:4040`.

---

## Wszystkie komendy CLI

| Komenda | Działanie |
| :--- | :--- |
| `python main.py prepare-data --mode sample\|full` | Weryfikuje istniejące pliki Parquet lub pobiera brakujące z Hugging Face |
| `python main.py eda --mode sample\|full` | Czyszczenie, deduplikacja po `Site`, statystyki, rozkłady, korelacje i Chi-kwadrat |
| `python main.py train-clf --mode sample\|full` | Problem 1: klasyfikacja wyniku partii (`LR`, `RF`, `GBT` + baseline Elo) |
| `python main.py train-cluster --mode sample\|full` | Problem 2: grupowanie otwarć (`KMeans` vs `GMM`, `k=2..8`, PCA 2D) |
| `python main.py verify-models --mode sample\|full` | Ponowny odczyt wszystkich 5 `PipelineModel` z dysku i test inferencji |
| `python main.py run-all --mode sample\|full` | Uruchomienie całego potoku jedną komendą (w pełni idempotentnie) |
| `python main.py status` | Wyświetlenie stanu danych Parquet, kontenera Spark, wyników i zapisanych modeli |
| `python main.py reset` | Usunięcie kontenera Spark, `output/` i `models/` (zostawia pobrane Parquet) |
| `python main.py reset --all --yes` | Pełny reset (usuwa kontener Spark, `output/`, `models/` i lokalny katalog `LICHESS_DATA_DIR`) |
| `python -m streamlit run dashboard.py` | Uruchomienie interaktywnego dashboardu Streamlit + Plotly |

---

## Kluczowe założenia metodologiczne (ocena 5,0)

1. **Ochrona przed wyciekiem danych (Data Leakage) i higiena cech:**
   * Przy odczycie Parquet jawnie pomijane są kolumny `UTCTime` (typ `time32[ms]`), `WhiteRatingDiff`, `BlackRatingDiff`, `White`, `Black`.
   * W Problemie 1 dodatkowo wykluczane są `Termination`, `movetext` i `num_moves` (dane znane dopiero po zakończeniu partii). Zestaw cech obejmuje cechy przedmeczowe oraz wczesnodebiutową rodzinę otwarcia `eco_volume` (`A`–`E`).
   * W `LogisticRegression` usunięto ścisłą współliniowość cech ciągłych (zostawiono `elo_diff`, `avg_elo`, `base_time`, `increment`), a w drzewach (`RandomForest`, `GBT`) zachowano pełny zestaw 13 cech.
   * Podział na `train` i `test` (w `full` podział czasowy: lipiec–listopad vs grudzień 2015) odbywa się **przed** wywołaniem `.fit()` na jakimkolwiek `StringIndexer`, `OneHotEncoder`, `StandardScaler` czy klasyfikatorze.
2. **Wydajność w Spark DataFrame i bezpieczeństwo pamięci (`full`):**
   * Zliczanie posunięć z `movetext` realizowane jest w 100% natywnie w JVM (`split` + `filter` + `rlike` + `size`, zero Python UDF), po czym kolumna `movetext` jest natychmiast usuwana (`.drop("movetext")`).
   * Wielokrotnie używane DataFrame są buforowane przez `persist(StorageLevel.MEMORY_AND_DISK)` i jawnie zwalniane przez `unpersist()` w blokach `try...finally`.
   * Korelacja Pearsona jest zawsze liczona na 100% danych; korelacja Spearmana (wymagająca globalnego sortowania w Spark ML) jest w trybie `full` liczona po zwolnieniu `clean_df` na deterministycznej próbie `1 000 000` partii (z jawnym zapisem w raporcie).
   * Test Chi-kwadrat uzupełniono o miarę siły efektu **V Craméra**, a grupowanie `GaussianMixture` o kryterium **BIC**.
3. **Powtarzalność eksperymentów:**
   * Stałe ziarno losowości `RANDOM_SEED=42` we wszystkich algorytmach i podziałach.
   * Pełna konfiguracja (wersje Spark/Python/Java/NumPy, parametry pamięci/partycji, podziały, siatki parametrów, czasy) zapisywana jest do `output/<mode>/experiment_config.json`.
   * Wszystkie 5 wytrenowanych modeli (`clf_logistic_regression`, `clf_random_forest`, `clf_gbt`, `cluster_kmeans`, `cluster_gmm`) jest zapisywanych jako `PipelineModel` i automatycznie weryfikowanych po ponownym odczycie w etapie `verify-models`.
