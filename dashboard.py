import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import OUTPUT_DIR

st.set_page_config(
    page_title="Big Data Projekt 2 — Apache Spark & pyspark.ml",
    page_icon="♟️",
    layout="wide",
)

ECO_VOLUME_NAMES = {
    "A": "A — Flank Openings",
    "B": "B — Semi-Open Games",
    "C": "C — Open Games & French",
    "D": "D — Closed & Semi-Closed",
    "E": "E — Indian Defenses",
}

VIOLATION_LABELS = {
    "invalid_elo_out_of_400_3500": "Niepoprawne Elo (poza [400, 3500] / brak)",
    "invalid_result": "Niepoprawny wynik (poza 1-0 / 0-1 / 1/2-1/2)",
    "invalid_time_control_or_0_0": "Niepoprawne TimeControl (brak / '-' / 0+0)",
    "invalid_eco_or_opening": "Niepoprawne ECO lub Opening",
    "zero_moves": "Zerowa liczba ruchow",
    "invalid_site": "Brak lub pusty URL Site",
    "invalid_utc_date": "Brak daty UTCDate",
    "duplicate_site": "Duplikaty partii (ten sam URL Site)",
}


def _fmt_int(val) -> str:
    try:
        return f"{int(val):,}".replace(",", " ")
    except (TypeError, ValueError):
        return "-"


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_data(ttl=15)
def load_mode_artifacts(mode: str) -> dict:
    mode_dir = OUTPUT_DIR / mode
    return {
        "eda": _load_json(mode_dir / "eda_report.json"),
        "clf": _load_json(mode_dir / "problem1_classification.json"),
        "cluster": _load_json(mode_dir / "problem2_clustering.json"),
        "verify": _load_json(mode_dir / "verify_models.json"),
        "config": _load_json(mode_dir / "experiment_config.json"),
    }


def _default_mode_index() -> int:
    # Prefer full if results exist there, otherwise sample
    if (OUTPUT_DIR / "full" / "eda_report.json").exists():
        return 1
    return 0


# ==================== SIDEBAR ====================
st.sidebar.title("♟️ Big Data Projekt 2")
st.sidebar.caption("Apache Spark 3.5 • Spark DataFrame • pyspark.ml")

mode = st.sidebar.radio(
    "Tryb analizy:",
    options=["sample", "full"],
    index=_default_mode_index(),
    format_func=lambda m: "Probka (sample)" if m == "sample" else "Pelny zbior 6 mies. (full)",
)

if st.sidebar.button("Odswiez wyniki z output/"):
    st.cache_data.clear()

art = load_mode_artifacts(mode)

st.sidebar.markdown("---")
st.sidebar.subheader(f"Status wynikow ({mode})")
for key, label in [
    ("eda", "1. EDA i czyszczenie"),
    ("clf", "2. Problem 1 (Klasyfikacja)"),
    ("cluster", "3. Problem 2 (Grupowanie)"),
    ("verify", "4. Weryfikacja modeli"),
]:
    if art[key] is not None:
        st.sidebar.success(f"{label}: OK")
    else:
        st.sidebar.warning(f"{label}: brak")

# ==================== HEADER ====================
st.title("Inteligentny system analizy partii szachowych w Apache Spark")
st.markdown(
    f"Tryb aktywny: **`{mode}`** | Zrodlo: **Lichess/standard-chess-games (2015, natywny Parquet)** | "
    "Przetwarzanie, EDA i uczenie maszynowe w **Apache Spark (`Spark DataFrame` + `pyspark.ml`)**."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Jakosc danych i EDA",
        "2. Klasyfikacja wyniku partii",
        "3. Grupowanie otwarc",
        "4. Powtarzalnosc i modele",
    ]
)

# ==================== TAB 1: DATA QUALITY & EDA ====================
with tab1:
    eda = art["eda"]
    if eda is None:
        st.info(
            f"Brak wynikow EDA dla trybu `{mode}`. Uruchom:\n\n"
            f"`python main.py eda --mode {mode}` (lub `python main.py run-all --mode {mode}`)"
        )
    else:
        cl = eda["cleaning"]
        st.subheader("Raport czyszczenia danych i deduplikacji (URL Site)")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Wczytane partie (Parquet)", _fmt_int(cl["total_raw"]))
        c2.metric("Poprawne po walidacji", _fmt_int(cl["valid_before_dedup"]))
        c3.metric("Usuniete duplikaty (Site)", _fmt_int(cl["duplicates_removed"]))
        c4.metric("Finalny zbior czysty", _fmt_int(cl["final_clean"]))
        c5.metric("Retencja danych", f"{cl['retention_pct']:.2f}%")

        col_l, col_r = st.columns(2)
        with col_l:
            viol_rows = [
                {"Regula jakosci": VIOLATION_LABELS.get(k, k), "Liczba rekordow": int(v)}
                for k, v in cl["rule_violations"].items()
            ]
            viol_df = pd.DataFrame(viol_rows).sort_values("Liczba rekordow", ascending=True)
            fig_viol = px.bar(
                viol_df,
                x="Liczba rekordow",
                y="Regula jakosci",
                orientation="h",
                text_auto=True,
                title="Naruszenia regul walidacji i duplikaty (przed/po czyszczeniu)",
                color="Liczba rekordow",
                color_continuous_scale="Reds",
            )
            fig_viol.update_yaxes(
                categoryorder="array",
                categoryarray=viol_df["Regula jakosci"].tolist(),
            )
            fig_viol.update_layout(showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig_viol, use_container_width=True)
            st.caption(
                "Uwaga: jedna partia moze naruszac kilka regul jednoczesnie (np. brak posuniec implikuje brak otwarcia ECO), "
                "dlatego suma naruszen moze byc wieksza niz laczna liczba odrzuconych wierszy."
            )

        with col_r:
            miss_rows = [
                {"Kolumna": k, "Liczba brakow (NULL / pusty)": int(v)}
                for k, v in cl["missing_counts"].items()
            ]
            miss_df = pd.DataFrame(miss_rows).sort_values("Liczba brakow (NULL / pusty)", ascending=True)
            fig_miss = px.bar(
                miss_df,
                x="Liczba brakow (NULL / pusty)",
                y="Kolumna",
                orientation="h",
                text_auto=True,
                title="Brakujace wartosci w surowych danych",
                color="Liczba brakow (NULL / pusty)",
                color_continuous_scale="Oranges",
            )
            fig_miss.update_yaxes(
                categoryorder="array",
                categoryarray=miss_df["Kolumna"].tolist(),
            )
            fig_miss.update_layout(showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig_miss, use_container_width=True)

        st.markdown("---")
        st.subheader("Statystyki opisowe (Spark DataFrame + approxQuantile)")
        stats_df = pd.DataFrame(eda["descriptive_stats"])
        st.dataframe(stats_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("Rozklady kluczowych atrybutow")
        dist = eda["distributions"]

        r1c1, r1c2 = st.columns(2)
        with r1c1:
            elo_df = pd.DataFrame(dist["avg_elo_hist"]).sort_values("bin_order")
            fig_elo = px.bar(
                elo_df,
                x="label",
                y="count",
                title="Rozklad sredniego rankingu ELO graczy",
                labels={"label": "Przedzial sredniego ELO", "count": "Liczba partii"},
            )
            fig_elo.update_xaxes(categoryorder="array", categoryarray=elo_df["label"].tolist())
            st.plotly_chart(fig_elo, use_container_width=True)

        with r1c2:
            diff_df = pd.DataFrame(dist["elo_diff_hist"]).sort_values("bin_order")
            fig_diff = px.bar(
                diff_df,
                x="label",
                y="count",
                title="Rozklad roznicy rankingu (WhiteElo - BlackElo)",
                labels={"label": "Przedzial dELO", "count": "Liczba partii"},
            )
            fig_diff.update_xaxes(categoryorder="array", categoryarray=diff_df["label"].tolist())
            st.plotly_chart(fig_diff, use_container_width=True)

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            mv_df = pd.DataFrame(dist["num_moves_hist"]).sort_values("bin_order")
            fig_mv = px.bar(
                mv_df,
                x="label",
                y="count",
                title="Rozklad dlugosci partii (liczba pelnych posuniec)",
                labels={"label": "Liczba posuniec", "count": "Liczba partii"},
            )
            fig_mv.update_xaxes(categoryorder="array", categoryarray=mv_df["label"].tolist())
            st.plotly_chart(fig_mv, use_container_width=True)

        with r2c2:
            tc_df = pd.DataFrame(dist["time_category"])
            fig_tc = px.bar(
                tc_df,
                x="category",
                y="count",
                color="category",
                text_auto=".3s",
                title="Rozklad kategorii tempa gry (TimeControl)",
                labels={"category": "Tempo gry", "count": "Liczba partii"},
            )
            fig_tc.update_xaxes(categoryorder="array", categoryarray=tc_df["category"].tolist())
            fig_tc.update_layout(showlegend=False)
            st.plotly_chart(fig_tc, use_container_width=True)

        r3c1, r3c2 = st.columns(2)
        with r3c1:
            res_df = pd.DataFrame(dist["result"])
            fig_res = px.bar(
                res_df,
                x="category",
                y="count",
                color="category",
                text_auto=".3s",
                title="Rozklad wynikow partii",
                labels={"category": "Wynik", "count": "Liczba partii"},
            )
            fig_res.update_xaxes(categoryorder="array", categoryarray=res_df["category"].tolist())
            fig_res.update_layout(showlegend=False)
            st.plotly_chart(fig_res, use_container_width=True)

        with r3c2:
            eco_df = pd.DataFrame(dist["eco_volume"])
            eco_df["label"] = eco_df["category"].map(ECO_VOLUME_NAMES).fillna(eco_df["category"])
            fig_eco = px.bar(
                eco_df,
                x="label",
                y="count",
                color="category",
                text_auto=".3s",
                title="Rozklad rodzin otwarc ECO (A–E)",
                labels={"label": "Rodzina ECO", "count": "Liczba partii"},
            )
            fig_eco.update_xaxes(categoryorder="array", categoryarray=eco_df["label"].tolist())
            fig_eco.update_layout(showlegend=False)
            st.plotly_chart(fig_eco, use_container_width=True)

        r4c1, r4c2 = st.columns(2)
        with r4c1:
            term_df = pd.DataFrame(dist.get("termination", []))
            if not term_df.empty:
                fig_term = px.bar(
                    term_df,
                    x="category",
                    y="count",
                    color="category",
                    text_auto=".3s",
                    title="Rozklad sposobu zakonczenia partii (Termination)",
                    labels={"category": "Zakonczenie", "count": "Liczba partii"},
                )
                fig_term.update_xaxes(categoryorder="array", categoryarray=term_df["category"].tolist())
                fig_term.update_layout(showlegend=False)
                st.plotly_chart(fig_term, use_container_width=True)

        with r4c2:
            mon_df = pd.DataFrame(dist["monthly_games"])
            fig_mon = px.bar(
                mon_df,
                x="category",
                y="count",
                text_auto=".3s",
                title="Wolumen partii w czasie (UTCDate yyyy-MM)",
                labels={"category": "Miesiac", "count": "Liczba partii"},
            )
            fig_mon.update_xaxes(categoryorder="array", categoryarray=mon_df["category"].tolist())
            st.plotly_chart(fig_mon, use_container_width=True)

        st.markdown("---")
        st.subheader("Analiza korelacji (pyspark.ml.stat.Correlation)")
        corr = eda["correlations"]
        corr_method = st.radio(
            "Metoda korelacji:",
            options=["pearson", "spearman"],
            horizontal=True,
            format_func=lambda m: "Korelacja Pearsona (liniowa)" if m == "pearson" else "Korelacja Spearmana (rangowa)",
        )
        if corr_method == "pearson" and corr.get("pearson_rows"):
            st.caption(f"Obliczono na 100% oczyszczonego zbioru ({_fmt_int(corr['pearson_rows'])} partii).")
        elif corr_method == "spearman" and corr.get("spearman_rows"):
            if corr.get("spearman_is_sampled"):
                st.caption(
                    f"Obliczono na reprezentatywnej probie {_fmt_int(corr['spearman_rows'])} partii "
                    f"(ze stalym ziarnem losowosci) z {_fmt_int(corr.get('pearson_rows'))} w celu ochrony pamieci JVM; "
                    "korelacja Pearsona zawsze liczona jest na 100% danych."
                )
            else:
                st.caption(f"Obliczono na 100% oczyszczonego zbioru ({_fmt_int(corr['spearman_rows'])} partii).")
        mat_df = pd.DataFrame(corr[corr_method], index=corr["columns"], columns=corr["columns"])
        fig_corr = px.imshow(
            mat_df,
            text_auto=".3f",
            zmin=-1,
            zmax=1,
            color_continuous_scale="RdBu_r",
            aspect="auto",
            title=f"Macierz korelacji ({corr_method.capitalize()}) dla atrybutow numerycznych",
        )
        st.plotly_chart(fig_corr, use_container_width=True)

        st.markdown("---")
        st.subheader("Test niezaleznosci Chi-kwadrat + V Cramera (pyspark.ml.stat.ChiSquareTest vs Result)")
        chi_df = pd.DataFrame(eda["chi_square"])
        chi_display = chi_df.copy()
        if "p_value" in chi_display.columns:
            chi_display["p_value"] = chi_display["p_value"].apply(
                lambda v: "< 1e-12" if (v is not None and float(v) < 1e-12) else (f"{float(v):.6g}" if v is not None else "-")
            )
        c_chi1, c_chi2 = st.columns([1.15, 1.0])
        with c_chi1:
            st.dataframe(chi_display, use_container_width=True, hide_index=True)
            st.caption(
                "Konwencja `day_of_week` w Spark SQL: 1 = niedziela, 2 = poniedzialek, ..., 7 = sobota. "
                "V Cramera mierzy sile zaleznosci (0 = brak, 1 = pelna) niezaleznie od wielkosci proby."
            )
        with c_chi2:
            bar_metric = "cramers_v" if "cramers_v" in chi_df.columns and chi_df["cramers_v"].notna().any() else "statistic"
            chi_sorted = chi_df.sort_values(bar_metric, ascending=True)
            fig_chi = px.bar(
                chi_sorted,
                x=bar_metric,
                y="feature",
                orientation="h",
                color="significant_005",
                text_auto=".4f" if bar_metric == "cramers_v" else ".1f",
                title=(
                    "Sila zaleznosci V Cramera (cecha kategoryczna vs Result)"
                    if bar_metric == "cramers_v"
                    else "Statystyka testowa Chi-kwadrat (zaleznosc cechy z wynikiem Result)"
                ),
                labels={
                    "cramers_v": "V Cramera",
                    "statistic": "Statystyka Chi2",
                    "feature": "Cecha kategoryczna",
                    "significant_005": "p < 0.05",
                },
            )
            fig_chi.update_yaxes(categoryorder="array", categoryarray=chi_sorted["feature"].tolist())
            st.plotly_chart(fig_chi, use_container_width=True)

# ==================== TAB 2: PROBLEM 1 — CLASSIFICATION ====================
with tab2:
    clf = art["clf"]
    if clf is None:
        st.info(
            f"Brak wynikow Problem 1 dla trybu `{mode}`. Uruchom:\n\n"
            f"`python main.py train-clf --mode {mode}` (lub `python main.py run-all --mode {mode}`)"
        )
    else:
        st.subheader("Problem 1: Klasyfikacja wyniku partii (1-0 vs 0-1, cechy przedmeczowe i wczesnodebiutowe ECO)")
        counts = clf["dataset_counts"]
        models = clf["models"]
        elo_m = next((m for m in models if m["model_key"] == "elo_baseline"), None)
        # Final model = best validation ROC-AUC (the test set is used only for reporting)
        best_m = max(
            (m for m in models if m["model_key"] != "elo_baseline"),
            key=lambda m: m.get("best_val_roc_auc") or 0.0,
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Zbior treningowy (train)", _fmt_int(counts["train_count"]))
        k2.metric("Zbior testowy (test)", _fmt_int(counts["test_count"]))
        delta_auc = (
            f"{(best_m['metrics']['roc_auc'] - elo_m['metrics']['roc_auc']):+.4f} vs Elo"
            if elo_m and best_m["metrics"]["roc_auc"] is not None and elo_m["metrics"]["roc_auc"] is not None
            else None
        )
        k3.metric(
            f"Testowy ROC-AUC ({best_m['display_name']})",
            f"{best_m['metrics']['roc_auc']:.4f}",
            delta_auc,
        )
        k4.metric(
            f"LogLoss ({best_m['display_name']})",
            f"{best_m['metrics']['log_loss']:.4f}",
            (
                f"{(best_m['metrics']['log_loss'] - elo_m['metrics']['log_loss']):+.4f} vs Elo"
                if elo_m and best_m["metrics"]["log_loss"] is not None and elo_m["metrics"]["log_loss"] is not None
                else None
            ),
            delta_color="inverse",
        )

        scope_note = clf["features"].get("scope_note", "")
        st.caption(
            f"Podzial danych: **{clf['split_strategy']}** | Strojenie: **{clf['tuning_strategy']}** | "
            f"Wykluczone kolumny (data leakage): `{', '.join(clf['features']['excluded_data_leakage'])}`"
            + (f"\n\n{scope_note}" if scope_note else "")
        )

        st.success(
            f"Model koncowy: **{best_m['display_name']}** — najwyzszy walidacyjny ROC-AUC "
            f"({best_m['best_val_roc_auc']:.4f}). Zbior testowy sluzy wylacznie do koncowej oceny."
        )

        # Comparison table
        comp_rows = []
        for m in models:
            met = m["metrics"]
            comp_rows.append(
                {
                    "Model": m["display_name"],
                    "ROC-AUC": met["roc_auc"],
                    "PR-AUC": met["pr_auc"],
                    "Accuracy": met["accuracy"],
                    "F1": met["f1"],
                    "Precision": met["precision"],
                    "Recall": met["recall"],
                    "LogLoss": met["log_loss"],
                    "Najlepsze parametry": json.dumps(m.get("best_params", {}), ensure_ascii=False)
                    if m["model_key"] != "elo_baseline"
                    else m.get("formula", "Wzor Elo"),
                }
            )
        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        # Grouped bar chart of key classification metrics
        metric_melt = comp_df.melt(
            id_vars=["Model"],
            value_vars=["ROC-AUC", "PR-AUC", "Accuracy", "F1"],
            var_name="Metryka",
            value_name="Wartosc",
        )
        model_order = comp_df["Model"].tolist()
        fig_comp = px.bar(
            metric_melt,
            x="Model",
            y="Wartosc",
            color="Metryka",
            barmode="group",
            text_auto=".4f",
            title="Porownanie metryk na zbiorze testowym (3 modele pyspark.ml vs Baseline Elo)",
        )
        fig_comp.update_xaxes(categoryorder="array", categoryarray=model_order)
        fig_comp.update_yaxes(range=[0.4, 1.0])
        st.plotly_chart(fig_comp, use_container_width=True)

        # ROC curve + Confusion matrix
        c_roc, c_cm = st.columns([1.2, 1.0])
        with c_roc:
            fig_roc = go.Figure()
            for m in models:
                pts = m.get("roc_curve", [])
                if not pts:
                    continue
                auc_val = m["metrics"]["roc_auc"]
                dash = "dash" if m["model_key"] == "elo_baseline" else "solid"
                fig_roc.add_trace(
                    go.Scatter(
                        x=[p["fpr"] for p in pts],
                        y=[p["tpr"] for p in pts],
                        mode="lines",
                        name=f"{m['display_name']} (AUC={auc_val:.4f})",
                        line=dict(width=2.5, dash=dash),
                    )
                )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Klasyfikator losowy (AUC=0.5000)",
                    line=dict(color="gray", width=1.5, dash="dot"),
                )
            )
            fig_roc.update_layout(
                title="Krzywa ROC na zbiorze testowym",
                xaxis_title="False Positive Rate (FPR)",
                yaxis_title="True Positive Rate (TPR)",
                legend=dict(yanchor="bottom", y=0.02, xanchor="right", x=0.98),
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        with c_cm:
            selected_model_name = st.selectbox(
                "Wybierz model do inspekcji macierzy pomylek i waznosci cech:",
                options=[m["display_name"] for m in models],
                index=next(
                    (i for i, m in enumerate(models) if m["model_key"] == best_m["model_key"]),
                    0,
                ),
            )
            sel_m = next(m for m in models if m["display_name"] == selected_model_name)
            cm = sel_m["confusion_matrix"]
            total_cm = max(cm["total"], 1)
            z_vals = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
            text_vals = [
                [
                    f"TN: {_fmt_int(cm['tn'])}<br>({cm['tn'] / total_cm * 100:.1f}%)",
                    f"FP: {_fmt_int(cm['fp'])}<br>({cm['fp'] / total_cm * 100:.1f}%)",
                ],
                [
                    f"FN: {_fmt_int(cm['fn'])}<br>({cm['fn'] / total_cm * 100:.1f}%)",
                    f"TP: {_fmt_int(cm['tp'])}<br>({cm['tp'] / total_cm * 100:.1f}%)",
                ],
            ]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=z_vals,
                    x=["Pred: 0-1 (Czarne)", "Pred: 1-0 (Biale)"],
                    y=["Rzecz: 0-1 (Czarne)", "Rzecz: 1-0 (Biale)"],
                    text=text_vals,
                    texttemplate="%{text}",
                    colorscale="Blues",
                    showscale=False,
                )
            )
            fig_cm.update_layout(title=f"Macierz pomylek — {sel_m['display_name']}")
            st.plotly_chart(fig_cm, use_container_width=True)

        # Feature importance / coefficients
        fi_list = sel_m.get("feature_importance", [])
        if fi_list:
            st.markdown("---")
            fi_df = pd.DataFrame(fi_list).head(15)
            fi_plot = fi_df.iloc[::-1]
            fi_type = fi_list[0].get("type", "importance")
            title_fi = (
                f"Wspolczynniki modelu (kierunek wplywu na wygrana bialych) — {sel_m['display_name']}"
                if fi_type == "coefficient"
                else f"Waznosc cech (Feature Importance) — {sel_m['display_name']}"
            )
            fig_fi = px.bar(
                fi_plot,
                x="value",
                y="feature",
                orientation="h",
                text_auto=".4f",
                color="value",
                color_continuous_scale="RdBu" if fi_type == "coefficient" else "Viridis",
                color_continuous_midpoint=0 if fi_type == "coefficient" else None,
                title=title_fi,
                labels={"value": "Wartosc", "feature": "Cecha"},
            )
            fig_fi.update_yaxes(categoryorder="array", categoryarray=fi_plot["feature"].tolist())
            st.plotly_chart(fig_fi, use_container_width=True)
            st.caption("Konwencja `day_of_week`: 1 = niedziela, 2 = poniedzialek, ..., 7 = sobota.")

        # Hyperparameter tuning table
        st.markdown("---")
        st.subheader("Wyniki doboru hiperparametrow (ParamGridBuilder + TrainValidationSplit)")
        tuning_df = pd.DataFrame(clf.get("tuning_results", []))
        if not tuning_df.empty:
            tuning_df["Parametry"] = tuning_df["params"].apply(lambda d: json.dumps(d, ensure_ascii=False))
            tuning_df["Konfiguracja"] = tuning_df["display_name"] + " | " + tuning_df["Parametry"]
            t_sorted = tuning_df.sort_values("val_roc_auc", ascending=True)
            fig_tune = px.bar(
                t_sorted,
                x="val_roc_auc",
                y="Konfiguracja",
                color="display_name",
                orientation="h",
                text_auto=".4f",
                title="Walidacyjny ROC-AUC dla wszystkich przetestowanych konfiguracji",
                labels={"val_roc_auc": "Validation ROC-AUC", "display_name": "Algorytm"},
                height=max(380, len(t_sorted) * 28),
            )
            fig_tune.update_yaxes(categoryorder="array", categoryarray=t_sorted["Konfiguracja"].tolist())
            st.plotly_chart(fig_tune, use_container_width=True)

            st.dataframe(
                tuning_df[["display_name", "Parametry", "val_roc_auc", "is_best"]].rename(
                    columns={
                        "display_name": "Algorytm",
                        "val_roc_auc": "Val ROC-AUC",
                        "is_best": "Najlepsza w modelu",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

# ==================== TAB 3: PROBLEM 2 — CLUSTERING ====================
with tab3:
    clu = art["cluster"]
    if clu is None:
        st.info(
            f"Brak wynikow Problem 2 dla trybu `{mode}`. Uruchom:\n\n"
            f"`python main.py train-cluster --mode {mode}` (lub `python main.py run-all --mode {mode}`)"
        )
    else:
        st.subheader("Problem 2: Grupowanie otwarc szachowych (KMeans vs GaussianMixture + PCA 2D)")
        km_data = clu["kmeans"]
        gmm_data = clu["gmm"]
        pca_data = clu["pca_2d"]
        ev = pca_data["explained_variance_ratio"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Klasteryzowane otwarcia", _fmt_int(clu["openings_count"]), f"prog >= {clu['min_games_threshold']} gier")
        k2.metric(
            "KMeans (najlepsze k)",
            f"k = {km_data['best_k']}",
            f"Silhouette = {km_data['best_silhouette']:.4f}",
        )
        bic_note = (
            f"Sil={gmm_data['best_silhouette']:.4f} | BIC k={gmm_data['best_k_by_bic']}"
            if gmm_data.get("best_k_by_bic") is not None
            else f"Silhouette = {gmm_data['best_silhouette']:.4f}"
        )
        k3.metric(
            "GMM (najlepsze k)",
            f"k = {gmm_data['best_k']}",
            bic_note,
        )
        k4.metric(
            "Wariancja wyjasniona PCA 2D",
            f"{(pca_data['cumulative_explained_variance'] or 0) * 100:.1f}%",
            f"PC1={ev[0] * 100:.1f}%, PC2={ev[1] * 100:.1f}%" if len(ev) >= 2 else None,
        )

        km_wins = (km_data["best_silhouette"] or -1.0) >= (gmm_data["best_silhouette"] or -1.0)
        final_name, final_data = ("KMeans", km_data) if km_wins else ("GaussianMixture", gmm_data)
        st.success(
            f"Rozwiazanie koncowe: **{final_name}, k={final_data['best_k']}** — najwyzszy Silhouette "
            f"({final_data['best_silhouette']:.4f}), jedyna miara wspolna dla obu algorytmow "
            "(WSSSE dotyczy tylko KMeans, a BIC tylko GMM)."
        )

        # Scan k=2..8 charts
        km_scan_df = pd.DataFrame(km_data["scan"])
        gmm_scan_df = pd.DataFrame(gmm_data["scan"])
        scan_both = pd.concat([km_scan_df, gmm_scan_df], ignore_index=True)

        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            fig_sil = px.line(
                scan_both.dropna(subset=["silhouette"]),
                x="k",
                y="silhouette",
                color="algorithm",
                markers=True,
                title="Silhouette Score (k = 2..8): KMeans vs GMM",
                labels={"k": "Liczba klastrow k", "silhouette": "Silhouette (wyzej = lepiej)", "algorithm": "Algorytm"},
            )
            st.plotly_chart(fig_sil, use_container_width=True)

        with sc2:
            fig_wssse = px.line(
                km_scan_df.dropna(subset=["wssse"]),
                x="k",
                y="wssse",
                markers=True,
                title="Metoda lokcia (WSSSE / Training Cost) — KMeans",
                labels={"k": "Liczba klastrow k", "wssse": "WSSSE"},
            )
            st.plotly_chart(fig_wssse, use_container_width=True)

        with sc3:
            gmm_ll_df = gmm_scan_df.dropna(subset=["log_likelihood"])
            if not gmm_ll_df.empty:
                gmm_metric_choice = (
                    st.radio(
                        "Kryterium GMM:",
                        options=["bic", "log_likelihood"],
                        horizontal=True,
                        format_func=lambda x: "BIC (nizej = lepiej)" if x == "bic" else "Log-Likelihood (wyzej = lepiej)",
                    )
                    if "bic" in gmm_ll_df.columns and gmm_ll_df["bic"].notna().any()
                    else "log_likelihood"
                )
                fig_ll = px.line(
                    gmm_ll_df.dropna(subset=[gmm_metric_choice]),
                    x="k",
                    y=gmm_metric_choice,
                    markers=True,
                    title=(
                        "BIC (k = 2..8, nizej = lepiej) — GaussianMixture"
                        if gmm_metric_choice == "bic"
                        else "Log-Likelihood (k = 2..8) — GaussianMixture"
                    ),
                    labels={
                        "k": "Liczba klastrow k",
                        "bic": "BIC",
                        "log_likelihood": "Log-Likelihood",
                    },
                )
                st.plotly_chart(fig_ll, use_container_width=True)
            else:
                st.warning("Brak wartosci Log-Likelihood dla GMM.")

        st.markdown("---")
        # PCA 2D scatter
        points_df = pd.DataFrame(pca_data["points"])
        points_df["cluster_kmeans_str"] = "Klaster " + points_df["cluster_kmeans"].astype(str)
        points_df["cluster_gmm_str"] = "Klaster " + points_df["cluster_gmm"].astype(str)

        color_opt = st.radio(
            "Koloruj otwarcia na projekcji 2D PCA wedlug:",
            options=["cluster_kmeans_str", "cluster_gmm_str", "eco_volume"],
            horizontal=True,
            format_func=lambda x: {
                "cluster_kmeans_str": f"KMeans (k={km_data['best_k']})",
                "cluster_gmm_str": f"GaussianMixture (k={gmm_data['best_k']})",
                "eco_volume": "Klasyczna rodzina ECO (A–E)",
            }[x],
        )

        pc1_lbl = f"PC1 ({ev[0] * 100:.1f}% wariancji)" if len(ev) >= 1 else "PC1"
        pc2_lbl = f"PC2 ({ev[1] * 100:.1f}% wariancji)" if len(ev) >= 2 else "PC2"

        fig_pca = px.scatter(
            points_df,
            x="pc1",
            y="pc2",
            color=color_opt,
            size="total_games",
            size_max=34,
            hover_name="opening",
            hover_data=[
                "eco",
                "eco_volume",
                "total_games",
                "avg_elo",
                "avg_moves",
                "white_win_rate",
                "draw_rate",
                "time_forfeit_rate",
                "bullet_share",
                "classical_share",
            ],
            title="Projekcja 2D PCA profili otwarc szachowych (rozmiar = liczba partii)",
            labels={"pc1": pc1_lbl, "pc2": pc2_lbl},
            height=540,
        )
        st.plotly_chart(fig_pca, use_container_width=True)

        st.markdown("---")
        st.subheader("Profile klastrow i porownanie z klasyfikacja ECO")
        algo_choice = st.radio(
            "Algorytm do szczegolowej inspekcji profili:",
            options=["kmeans", "gmm"],
            horizontal=True,
            format_func=lambda a: f"KMeans (k={km_data['best_k']})" if a == "kmeans" else f"GaussianMixture (k={gmm_data['best_k']})",
        )
        chosen = km_data if algo_choice == "kmeans" else gmm_data
        prof_rows = [
            {
                "Klaster": p["cluster"],
                "Otwarcia": p["openings_count"],
                "Suma partii": p["total_games"],
                "Sr. ELO": p["avg_elo"],
                "Std ELO": p["std_elo"],
                "Sr. ruchow": p["avg_moves"],
                "Std ruchow": p["std_moves"],
                "White win": p["white_win_rate"],
                "Draw rate": p["draw_rate"],
                "Time forfeit": p["time_forfeit_rate"],
                "Bullet share": p["bullet_share"],
                "Classical share": p["classical_share"],
                "Dominujace ECO": p["dominant_eco"],
            }
            for p in chosen["cluster_profiles"]
        ]
        st.dataframe(pd.DataFrame(prof_rows), use_container_width=True, hide_index=True)

        # ECO distribution per cluster
        eco_ct_df = pd.DataFrame(chosen["eco_crosstab"])
        eco_ct_df["Klaster"] = "Klaster " + eco_ct_df["cluster"].astype(str)
        cluster_order = [f"Klaster {p['cluster']}" for p in chosen["cluster_profiles"]]
        fig_eco_ct = px.bar(
            eco_ct_df,
            x="Klaster",
            y="share_pct",
            color="eco_volume",
            barmode="stack",
            title="Rozklad rodzin ECO (A–E) wewnatrz odkrytych klastrow (%)",
            labels={"share_pct": "Udzial otwarc (%)", "eco_volume": "Rodzina ECO"},
            category_orders={"eco_volume": ["A", "B", "C", "D", "E"]},
        )
        fig_eco_ct.update_xaxes(categoryorder="array", categoryarray=cluster_order)
        st.plotly_chart(fig_eco_ct, use_container_width=True)

        # Top example openings per cluster
        st.markdown("#### Najpopularniejsze otwarcia w poszczegolnych klastrach")
        cols_per_row = min(3, max(1, len(chosen["cluster_profiles"])))
        profiles_list = chosen["cluster_profiles"]
        for i in range(0, len(profiles_list), cols_per_row):
            cols = st.columns(cols_per_row)
            for col_ui, prof in zip(cols, profiles_list[i : i + cols_per_row]):
                with col_ui:
                    st.markdown(
                        f"**Klaster {prof['cluster']}** ({prof['openings_count']} otwarc, "
                        f"sr. ELO {prof['avg_elo']:.0f}, sr. {prof['avg_moves']:.1f} ruchow)"
                    )
                    top_df = pd.DataFrame(prof["top_openings"])
                    st.dataframe(
                        top_df[["eco", "opening", "total_games", "avg_elo", "white_win_rate"]],
                        use_container_width=True,
                        hide_index=True,
                    )

# ==================== TAB 4: REPRODUCIBILITY & SAVED MODELS ====================
with tab4:
    cfg = art["config"]
    ver = art["verify"]

    st.subheader("Konfiguracja eksperymentu, wersje srodowiska i czasy wykonania")
    if cfg is None:
        st.info(f"Brak pliku `output/{mode}/experiment_config.json`. Uruchom: `python main.py run-all --mode {mode}`.")
    else:
        env = cfg.get("environment", {})
        sc = cfg.get("spark_config", {})

        e1, e2, e3, e4, e5 = st.columns(5)
        e1.metric("Apache Spark", env.get("spark_version", "-"))
        e2.metric("Python (kontener)", env.get("python_version", "-"))
        e3.metric("Java (JVM)", env.get("java_version", "-"))
        e4.metric("Ziarno losowosci (SEED)", str(cfg.get("seed", "-")))
        e5.metric("Driver Memory / Partitions", f"{sc.get('driver_memory', '-')} / {sc.get('shuffle_partitions', '-')}")

        stages = cfg.get("stages", {})
        stage_rows = []
        for s_name, s_data in stages.items():
            stage_rows.append(
                {
                    "Etap": s_name,
                    "Status": s_data.get("status", "-"),
                    "Czas wykonania (s)": s_data.get("elapsed_seconds", 0.0),
                    "Ukonczono (UTC)": s_data.get("completed_at_utc", "-"),
                }
            )
        if stage_rows:
            st_df = pd.DataFrame(stage_rows)
            c_t1, c_t2 = st.columns([1.0, 1.2])
            with c_t1:
                st.dataframe(st_df, use_container_width=True, hide_index=True)
            with c_t2:
                fig_time = px.bar(
                    st_df,
                    x="Etap",
                    y="Czas wykonania (s)",
                    color="Status",
                    text_auto=".1f",
                    title="Czas wykonania poszczegolnych etapow potoku Spark",
                )
                fig_time.update_xaxes(categoryorder="array", categoryarray=st_df["Etap"].tolist())
                st.plotly_chart(fig_time, use_container_width=True)

        with st.expander("Pelny JSON konfiguracji eksperymentu (experiment_config.json)"):
            st.json(cfg)

    st.markdown("---")
    st.subheader("Status zapisu i ponownego odczytu modeli (PipelineModel.load)")
    if ver is None:
        st.info(
            f"Brak raportu weryfikacji modeli dla trybu `{mode}`. Uruchom:\n\n"
            f"`python main.py verify-models --mode {mode}`"
        )
    else:
        if ver.get("all_ok"):
            st.success(
                f"Wszystkie zapisane modele ({ver['verified_count']}/{ver['expected_count']}) zostaly "
                "poprawnie wczytane z dysku przez `PipelineModel.load()` i przeszly test predykcji."
            )
        else:
            st.error(
                f"Zweryfikowano {ver['verified_count']}/{ver['expected_count']} modeli — sprawdz bledy ponizej."
            )

        ver_rows = []
        for m in ver.get("models", []):
            ver_rows.append(
                {
                    "Model": m["display_name"],
                    "Zadanie": m["task_type"],
                    "Sciezka": m["model_path"],
                    "Rozmiar (MB)": m["size_mb"],
                    "Etapy Pipeline": " -> ".join(m.get("stages", [])),
                    "Wiersze testowe": m["rows_scored"],
                    "Null pred.": m["null_predictions"],
                    "Czas load+predict (s)": m["load_and_predict_seconds"],
                    "Status": m["status"],
                }
            )
        st.dataframe(pd.DataFrame(ver_rows), use_container_width=True, hide_index=True)

        st.markdown("#### Podglad testowych predykcji po ponownym odczycie modeli z dysku")
        for m in ver.get("models", []):
            if m.get("sample_predictions"):
                with st.expander(f"{m['display_name']} (`{m['model_path']}`) — probka predykcji"):
                    st.dataframe(pd.DataFrame(m["sample_predictions"]), use_container_width=True, hide_index=True)
