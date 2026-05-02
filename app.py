"""
Streamlit visualization dashboard — Segmental AI Take-Home
Run: streamlit run app.py
"""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

RESULTS_PATH = Path("results/results.csv")
GT_PATH = Path("data/ground_truth.json")

FIELD_LABELS = {
    "americas_revenue": "Americas / North America Revenue",
    "rd_expense":       "R&D / Technology Expense",
    "cost_of_revenue":  "Cost of Revenue",
}
ITERATION_LABELS = {
    "v1": "V1 — Baseline (raw PDF)",
    "v2": "V2 — Table Extraction",
    "v3": "V3 — Targeted Retrieval",
    "v4": "V4 — Structured + Validation",
}
ERROR_COLORS = {
    "correct": "#2ecc71",
    "wrong_line_item": "#e67e22",
    "wrong_period": "#e74c3c",
    "wrong_segment": "#9b59b6",
    "parse_failure": "#95a5a6",
    "hallucination": "#c0392b",
    "unit_error": "#f39c12",
    "unknown_error": "#7f8c8d",
}

st.set_page_config(
    page_title="Segmental AI — 10-K Extraction",
    page_icon="📊",
    layout="wide",
)

st.title("10-K Financial Data Extraction Pipeline")
st.caption("Segmental AI Take-Home | Big Tech 10-Ks | Fields: Americas Revenue, R&D Expense, Cost of Revenue")

# ── Load data ──────────────────────────────────────────────────────────────────

@st.cache_data
def load_results() -> pd.DataFrame | None:
    if not RESULTS_PATH.exists():
        return None
    df = pd.read_csv(RESULTS_PATH)
    df["iteration_label"] = df["iteration"].map(ITERATION_LABELS).fillna(df["iteration"])
    df["field_label"] = df["field"].map(FIELD_LABELS).fillna(df["field"])
    return df


@st.cache_data
def load_ground_truth() -> dict | None:
    if not GT_PATH.exists():
        return None
    with open(GT_PATH) as f:
        return json.load(f)


df = load_results()
gt = load_ground_truth()

if df is None:
    st.warning("No results yet. Run the pipeline first:")
    st.code("python src/pipeline.py", language="bash")
    st.stop()

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["Accuracy Dashboard", "Data Explorer", "Error Analysis"])

# ──────────────────────────────────────────────────────────────────────────────
# TAB 1 — Accuracy Dashboard
# ──────────────────────────────────────────────────────────────────────────────
with tab1:
    st.header("Extraction Accuracy by Iteration")

    summary = (
        df.groupby(["iteration", "iteration_label", "field", "field_label"])
        .agg(accuracy=("exact_match", "mean"), n=("ticker", "count"))
        .reset_index()
    )
    summary["accuracy_pct"] = summary["accuracy"] * 100
    summary = summary.sort_values("iteration")

    # Overall accuracy per iteration
    overall = (
        df.groupby(["iteration", "iteration_label"])
        .agg(accuracy=("exact_match", "mean"))
        .reset_index()
        .sort_values("iteration")
    )
    overall["accuracy_pct"] = overall["accuracy"] * 100

    col1, col2 = st.columns([2, 1])

    with col1:
        fig = px.bar(
            summary,
            x="iteration_label",
            y="accuracy_pct",
            color="field_label",
            barmode="group",
            title="Accuracy per Field & Iteration",
            labels={"accuracy_pct": "Accuracy (%)", "iteration_label": "Iteration", "field_label": "Field"},
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_layout(yaxis_range=[0, 105], legend_title="Field")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=overall["iteration_label"],
            y=overall["accuracy_pct"],
            mode="lines+markers+text",
            text=[f"{v:.0f}%" for v in overall["accuracy_pct"]],
            textposition="top center",
            marker=dict(size=12, color="#3498db"),
            line=dict(width=3),
        ))
        fig2.update_layout(
            title="Overall Accuracy Trend",
            yaxis_range=[0, 105],
            yaxis_title="Accuracy (%)",
            xaxis_title="",
            xaxis_tickangle=-20,
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Per-Company Accuracy Heatmap")
    latest_iter = sorted(df["iteration"].unique())[-1]
    heatmap_df = df[df["iteration"] == latest_iter].pivot_table(
        index="company", columns="field_label", values="exact_match"
    ) * 100

    fig3 = px.imshow(
        heatmap_df,
        color_continuous_scale=["#e74c3c", "#f39c12", "#2ecc71"],
        zmin=0, zmax=100,
        text_auto=True,
        title=f"Accuracy by Company & Field ({ITERATION_LABELS.get(latest_iter, latest_iter)})",
        labels=dict(color="Correct (%)"),
        aspect="auto",
    )
    st.plotly_chart(fig3, use_container_width=True)

# ──────────────────────────────────────────────────────────────────────────────
# TAB 2 — Data Explorer
# ──────────────────────────────────────────────────────────────────────────────
with tab2:
    st.header("Extracted Values vs. Ground Truth")

    col_iter, col_field = st.columns(2)
    selected_iter = col_iter.selectbox(
        "Iteration",
        options=sorted(df["iteration"].unique()),
        format_func=lambda x: ITERATION_LABELS.get(x, x),
        index=len(df["iteration"].unique()) - 1,
    )
    selected_field = col_field.selectbox(
        "Field",
        options=list(FIELD_LABELS.keys()),
        format_func=lambda x: FIELD_LABELS[x],
    )

    filtered = df[(df["iteration"] == selected_iter) & (df["field"] == selected_field)].copy()
    filtered = filtered.sort_values("company")

    if filtered.empty:
        st.info("No data for this combination.")
    else:
        fig4 = go.Figure()
        fig4.add_trace(go.Bar(
            x=filtered["company"],
            y=filtered["ground_truth"],
            name="Ground Truth",
            marker_color="#2c3e50",
            opacity=0.7,
        ))
        fig4.add_trace(go.Bar(
            x=filtered["company"],
            y=filtered["extracted"],
            name="Extracted",
            marker_color=[
                "#2ecc71" if correct else "#e74c3c"
                for correct in filtered["exact_match"]
            ],
            opacity=0.9,
        ))
        fig4.update_layout(
            barmode="group",
            title=f"{FIELD_LABELS[selected_field]} — {ITERATION_LABELS.get(selected_iter, selected_iter)}",
            yaxis_title="Millions USD",
            legend_title="",
        )
        st.plotly_chart(fig4, use_container_width=True)

        # Detail table
        display = filtered[["company", "ground_truth", "extracted", "relative_error", "exact_match", "error_type", "source"]].copy()
        display.columns = ["Company", "Ground Truth ($M)", "Extracted ($M)", "Rel. Error", "Correct", "Error Type", "Source"]
        display["Rel. Error"] = display["Rel. Error"].map(lambda x: f"{x:.1%}" if pd.notna(x) else "N/A")
        st.dataframe(display, use_container_width=True, hide_index=True)

# ──────────────────────────────────────────────────────────────────────────────
# TAB 3 — Error Analysis
# ──────────────────────────────────────────────────────────────────────────────
with tab3:
    st.header("Error Analysis")

    st.subheader("Error Type Distribution by Iteration")
    err_df = (
        df.groupby(["iteration_label", "error_type"])
        .size()
        .reset_index(name="count")
    )

    fig5 = px.bar(
        err_df,
        x="iteration_label",
        y="count",
        color="error_type",
        title="Error Types per Iteration",
        labels={"iteration_label": "Iteration", "count": "Number of Extractions", "error_type": "Error Type"},
        color_discrete_map=ERROR_COLORS,
    )
    st.plotly_chart(fig5, use_container_width=True)

    st.subheader("Error Breakdown — Latest Iteration")
    latest_iter = sorted(df["iteration"].unique())[-1]
    latest_df = df[df["iteration"] == latest_iter]
    err_counts = latest_df["error_type"].value_counts()

    col_pie, col_detail = st.columns([1, 2])

    with col_pie:
        fig6 = px.pie(
            values=err_counts.values,
            names=err_counts.index,
            title=f"Error Types ({ITERATION_LABELS.get(latest_iter, latest_iter)})",
            color=err_counts.index,
            color_discrete_map=ERROR_COLORS,
        )
        fig6.update_traces(textinfo="percent+label")
        st.plotly_chart(fig6, use_container_width=True)

    with col_detail:
        st.subheader("Failure Cases")
        failures = latest_df[latest_df["error_type"] != "correct"][
            ["company", "field_label", "ground_truth", "extracted", "error_type", "source"]
        ].rename(columns={
            "field_label": "Field",
            "ground_truth": "Truth ($M)",
            "extracted": "Extracted ($M)",
            "error_type": "Error",
            "source": "Source Snippet",
        })
        st.dataframe(failures, use_container_width=True, hide_index=True)

    st.subheader("Iteration-over-Iteration Improvement")
    improvement_df = (
        df.groupby(["iteration", "error_type"])
        .size()
        .reset_index(name="count")
        .sort_values("iteration")
    )
    correct_trend = improvement_df[improvement_df["error_type"] == "correct"].copy()
    total_per_iter = df.groupby("iteration").size().reset_index(name="total")
    correct_trend = correct_trend.merge(total_per_iter, on="iteration")
    correct_trend["accuracy_pct"] = correct_trend["count"] / correct_trend["total"] * 100
    correct_trend["iteration_label"] = correct_trend["iteration"].map(ITERATION_LABELS).fillna(correct_trend["iteration"])

    for _, row in correct_trend.iterrows():
        st.metric(
            label=ITERATION_LABELS.get(row["iteration"], row["iteration"]),
            value=f"{row['accuracy_pct']:.1f}%",
        )
