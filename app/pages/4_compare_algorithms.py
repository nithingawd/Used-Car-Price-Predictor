"""Compare the saved cross-validation results for all candidate algorithms."""

from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from components.data import model_card, report_table
from components.palette import PRIMARY_TINT
from components.ui import (
    format_inr,
    info_note,
    load_theme,
    page_header,
    panel,
    safely,
    section_header,
)

COMPONENT_DIR = Path(__file__).resolve().parents[1] / "components"
MODEL_LABELS = {
    "dummy": "Dummy baseline",
    "linear_regression": "Linear regression",
    "ridge": "Ridge",
    "lasso": "Lasso",
    "k_nearest_neighbors": "K-nearest neighbors",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
    "hist_gradient_boosting": "Histogram gradient boosting",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
}


def wheel_markup(models: pd.DataFrame, chosen: str) -> str:
    """Build the ring faces, selected-model details and index from the sorted benchmark."""
    cards, details, index_links = [], [], []
    for index, row in enumerate(models.itertuples(index=False)):
        name = escape(row.label)
        angle = index * 360 / len(models)
        cards.append(
            f'<button type="button" class="cp-wheel-card" data-model="{index}" '
            f'style="--orbit:{angle}deg">'
            f"<span>{name}</span><strong>{row.log_rmse_mean:.4f}</strong>"
            "<small>CV log RMSE</small></button>"
        )
        index_links.append(f'<li><button type="button" data-model="{index}">{name}</button></li>')
        note = (
            '<p class="cp-wheel-chosen">Selected after tuning</p>' if row.model_id == chosen else ""
        )
        details.append(
            f'<article data-model-detail="{index}" hidden><p>{escape(row.family)}</p>'
            f"<h2>{name}</h2>{note}<dl>"
            f"<div><dt>CV MAE</dt><dd>{format_inr(row.inr_mae)}</dd></div>"
            f"<div><dt>CV R² (log price)</dt><dd>{row.r2_mean:.4f}</dd></div>"
            f"<div><dt>Log RMSE fold std. dev.</dt><dd>{row.log_rmse_std:.4f}</dd></div>"
            "</dl></article>"
        )
    return (
        '<section class="cp-works-wheel" data-nav-parent="model_performance" '
        'aria-label="Algorithm carousel" tabindex="0" hidden>'
        f'<div class="cp-wheel-drum">{"".join(cards)}</div>'
        '<div class="cp-wheel-intro"><strong>CV benchmark</strong>'
        "<span>Scroll, drag, or select an algorithm</span></div>"
        f'<div class="cp-wheel-detail" aria-live="polite">{"".join(details)}</div>'
        f'<ul class="cp-wheel-index" aria-label="Algorithms">{"".join(index_links)}</ul>'
        '<div class="cp-wheel-controls" hidden>'
        '<button type="button" data-wheel-step="-1" aria-label="Previous algorithm">←</button>'
        '<button type="button" data-wheel-step="1" aria-label="Next algorithm">→</button>'
        '<button type="button" data-wheel-reset>All algorithms</button></div>'
        '<a class="cp-wheel-table-link" href="#full-benchmark">Full benchmark ↓</a></section>'
    )


def comparison_table(models: pd.DataFrame, chosen: str) -> None:
    """Show the sortable untuned benchmark and the separately measured tuned scores."""
    shown = models.set_index("model_id")[
        ["label", "log_rmse_mean", "log_rmse_std", "r2_mean", "inr_mae"]
    ]
    shown.columns = ["Algorithm", "CV log RMSE", "± std", "CV R² (log price)", "CV MAE (₹)"]
    styled = shown.style.apply(
        lambda row: [
            f"background-color: {PRIMARY_TINT}; font-weight: 600" if row.name == chosen else ""
            for _ in row
        ],
        axis=1,
    ).format(
        {
            "CV log RMSE": "{:.4f}",
            "± std": "{:.4f}",
            "CV R² (log price)": "{:.4f}",
            "CV MAE (₹)": format_inr,
        }
    )
    scores = report_table("train_vs_test")
    cv = scores.loc[scores["split"].str.contains("out-of-fold"), "rmse_log"].iloc[0]
    test = scores.loc[scores["split"].str.startswith("test"), "rmse_log"].iloc[0]
    with panel("benchmark"):
        st.html('<div id="full-benchmark" tabindex="-1"></div>')
        section_header("Full cross-validation benchmark")
        st.dataframe(styled, hide_index=True, width="stretch")
        st.caption(
            f"After tuning, {MODEL_LABELS.get(chosen, chosen)} scored {cv:.4f} log RMSE "
            f"in cross-validation and {test:.4f} on the held-out test set."
        )


def algorithm_comparison() -> None:
    """Render Works Wheel and the complete comparison using existing report artifacts."""
    cv = report_table("cv_results")
    if cv.empty:
        info_note("The benchmark has no results yet. Run `python tasks.py train` and reload.")
        return
    candidates = report_table("model_candidates")[["model_id", "family"]]
    models = cv.merge(candidates, on="model_id", how="left", validate="one_to_one")
    models["family"] = models["family"].fillna("Candidate")
    models["label"] = models["model_id"].map(MODEL_LABELS).fillna(models["model_id"])
    models = models.sort_values("log_rmse_mean", kind="stable")
    chosen = model_card()["model_name"].split()[0]
    st.html(COMPONENT_DIR / "works-wheel.css")
    st.html(wheel_markup(models, chosen))
    script = (COMPONENT_DIR / "works-wheel.js").read_text(encoding="utf-8")
    st.html(f"<script>{script}</script>", unsafe_allow_javascript=True)
    comparison_table(models, chosen)


st.set_page_config(layout="wide")
load_theme()
st.page_link(
    "pages/2_model_performance.py", label="Model performance", icon=":material/arrow_back:"
)
page_header(
    "Compare the algorithms",
    "Untuned results from the same five training folds. Lower CV log RMSE means smaller "
    "prediction errors on the log-price scale.",
)
safely(algorithm_comparison, "The algorithm benchmark")
