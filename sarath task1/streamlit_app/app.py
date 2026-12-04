"""Streamlit ML Prototype for Customer Support Ticket Analytics & Decisions.

Implements the A -> K flowchart interactively using real scikit-learn models
from src/pipeline.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import (  # noqa: E402
    predict_single_ticket,
    run_full_pipeline,
)

st.set_page_config(
    page_title="SupportIQ — Ticket Analytics & ML Prototype",
    page_icon="🎫",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_default_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource(show_spinner="Training CSAT, Resolution Time & Segmentation models...")
def train_cached_pipeline(df_hash: int, raw_df: pd.DataFrame, n_clusters: int):
    del df_hash
    return run_full_pipeline(raw_df, n_clusters=n_clusters)


def main() -> None:
    st.title("🎫 Customer Support Ticket Intelligence Prototype")
    st.caption(
        "Flowchart Implementation: Dataset (A–E) → Prepare & Analyze (F) → "
        "Predict CSAT (H), Predict Resolution Time (I), Segment Customers (J) → Improve Support Decisions (K)"
    )

    with st.sidebar:
        st.header("Data & Model Controls")
        uploaded = st.file_uploader("Upload Custom Ticket CSV (optional)", type=["csv"])
        if uploaded is not None:
            raw_df = pd.read_csv(uploaded)
            st.success(f"Loaded uploaded file ({len(raw_df):,} rows)")
        else:
            default_path = ROOT / "data" / "customer_support_tickets.csv"
            raw_df = load_default_csv(str(default_path))
            st.info(f"Using generated sample dataset ({len(raw_df):,} rows)")

        n_clusters = st.slider("Customer Segments (K-Means k)", min_value=3, max_value=6, value=4)
        st.divider()
        st.markdown("**Flowchart Coverage**")
        st.markdown(
            "- **B**: Customer & Product Details\n"
            "- **C**: Ticket Information\n"
            "- **D**: Support Outcome\n"
            "- **E**: Service Experience Metrics\n"
            "- **F**: Prepare & Analyze Data\n"
            "- **H/I/J**: ML Models & Clustering\n"
            "- **K**: Improve Support Decisions"
        )

    df_hash = hash((len(raw_df), tuple(raw_df.columns), int(n_clusters)))
    artifacts = train_cached_pipeline(df_hash, raw_df, n_clusters)
    df = artifacts.prepared_df
    resolved = df[df["is_resolved"]]

    # Global KPI bar
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Tickets", f"{len(df):,}")
    c2.metric("Unique Customers", f"{df['customer_email'].nunique():,}")
    c3.metric("Avg CSAT Rating", f"{resolved['customer_satisfaction_rating'].mean():.2f} / 5")
    c4.metric("Avg First Response", f"{df['first_response_time_hours'].mean():.2f} h")
    c5.metric("Avg Resolution Time", f"{resolved['time_to_resolution_hours'].mean():.1f} h")

    tab_overview, tab_predict, tab_segments, tab_decisions = st.tabs(
        [
            "📊 Data & Prep (A–F)",
            "🤖 Predict CSAT & Resolution (H & I)",
            "👥 Customer Segments (J)",
            "🧭 Support Decisions (K)",
        ]
    )

    with tab_overview:
        st.subheader("Exploratory Overview & Data Preparation (Step F)")
        col_left, col_right = st.columns(2)
        with col_left:
            ch_df = (
                resolved.groupby("ticket_channel", as_index=False)
                .agg(
                    tickets=("ticket_id", "count"),
                    avg_csat=("customer_satisfaction_rating", "mean"),
                    avg_frt=("first_response_time_hours", "mean"),
                )
            )
            fig_ch = px.bar(
                ch_df,
                x="ticket_channel",
                y="avg_frt",
                color="avg_csat",
                color_continuous_scale="Tealgrn",
                title="First Response Time & CSAT by Channel",
                labels={"avg_frt": "Avg First Response (h)", "ticket_channel": "Channel"},
            )
            st.plotly_chart(fig_ch, use_container_width=True)

        with col_right:
            type_df = (
                resolved.groupby("ticket_type", as_index=False)
                .agg(
                    avg_res=("time_to_resolution_hours", "mean"),
                    avg_csat=("customer_satisfaction_rating", "mean"),
                )
                .sort_values("avg_res", ascending=True)
            )
            fig_type = px.bar(
                type_df,
                x="avg_res",
                y="ticket_type",
                orientation="h",
                color="avg_csat",
                color_continuous_scale="RdYlGn",
                title="Avg Resolution Time & CSAT by Ticket Type",
                labels={"avg_res": "Avg Resolution (h)", "ticket_type": "Ticket Type"},
            )
            st.plotly_chart(fig_type, use_container_width=True)

        st.markdown("#### Dataset Sample (Prepared Features)")
        st.dataframe(
            df[
                [
                    "ticket_id",
                    "customer_name",
                    "product_purchased",
                    "ticket_type",
                    "ticket_channel",
                    "ticket_priority",
                    "ticket_status",
                    "first_response_time_hours",
                    "time_to_resolution_hours",
                    "customer_satisfaction_rating",
                    "urgency_score",
                ]
            ].head(25),
            use_container_width=True,
        )

    with tab_predict:
        st.subheader("ML Predictors: Customer Satisfaction (H) & Resolution Time (I)")
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.markdown("##### H1: Customer Satisfaction Model")
            cm = artifacts.csat_metrics
            st.write(
                f"Test $R^2$: **{cm['r2']}** | MAE: **{cm['mae']} stars** | "
                f"Within ±1 star: **{cm['within_one_star_pct']}%**"
            )
            csat_imp_df = pd.DataFrame(artifacts.csat_feature_importance).head(8)
            st.plotly_chart(
                px.bar(
                    csat_imp_df.sort_values("importance"),
                    x="importance",
                    y="feature",
                    orientation="h",
                    title="Top CSAT Drivers",
                ),
                use_container_width=True,
            )

        with m_col2:
            st.markdown("##### I1: Resolution Time Model")
            rm = artifacts.resolution_metrics
            st.write(
                f"Test $R^2$: **{rm['r2']}** | MAE: **{rm['mae_hours']}h** | "
                f"24h SLA Classification Accuracy: **{rm['sla_24h_accuracy_pct']}%**"
            )
            res_imp_df = pd.DataFrame(artifacts.resolution_feature_importance).head(8)
            st.plotly_chart(
                px.bar(
                    res_imp_df.sort_values("importance"),
                    x="importance",
                    y="feature",
                    orientation="h",
                    title="Top Resolution Time Drivers",
                ),
                use_container_width=True,
            )

        st.divider()
        st.markdown("#### Live What-If Ticket Predictor")
        with st.form("ticket_simulator"):
            f1, f2, f3 = st.columns(3)
            with f1:
                product = st.selectbox("Product Purchased", sorted(df["product_purchased"].unique()))
                ticket_type = st.selectbox("Ticket Type", sorted(df["ticket_type"].unique()))
                channel = st.selectbox("Channel", sorted(df["ticket_channel"].unique()))
            with f2:
                priority = st.selectbox("Priority", ["Low", "Medium", "High", "Critical"], index=2)
                age = st.number_input("Customer Age", min_value=18, max_value=90, value=35)
                days_owned = st.number_input("Days Since Purchase", min_value=1, max_value=1500, value=90)
            with f3:
                frt = st.slider("First Response Time (hours)", 0.1, 24.0, 2.5, step=0.2)
                subject = st.text_input("Ticket Subject", "Sync error blocking team workflow")
                description = st.text_area(
                    "Ticket Description",
                    "Multiple users impacted and cannot proceed before tomorrow's deadline.",
                    height=70,
                )

            submitted = st.form_submit_button("Predict CSAT & Resolution Time", type="primary")

        if submitted:
            result = predict_single_ticket(
                {
                    "product_purchased": product,
                    "ticket_type": ticket_type,
                    "ticket_channel": channel,
                    "ticket_priority": priority,
                    "customer_age": age,
                    "days_since_purchase": days_owned,
                    "first_response_time_hours": frt,
                    "ticket_subject": subject,
                    "ticket_description": description,
                },
                artifacts.csat_model,
                artifacts.resolution_model,
            )
            r1, r2, r3 = st.columns(3)
            r1.metric("Estimated Resolution Time (I1)", f"{result['predicted_resolution_hours']} hrs")
            r2.metric("Estimated CSAT Rating (H1)", f"{result['predicted_csat']} / 5.0")
            r3.metric("SLA Risk Level (K)", result["risk_level"])
            st.info(f"**Recommended Action:** {result['recommendation']}")

    with tab_segments:
        st.subheader("Customer Segmentation by Ticket Patterns & Satisfaction (Step J)")
        st.caption(f"K-Means Silhouette Score: **{artifacts.segmentation_silhouette}**")
        seg_profiles_df = pd.DataFrame(artifacts.segment_profiles)
        st.dataframe(
            seg_profiles_df[
                [
                    "segment_name",
                    "customer_count",
                    "share_pct",
                    "avg_tickets",
                    "avg_csat",
                    "avg_resolution_hours",
                    "avg_first_response_hours",
                    "top_product",
                    "recommended_action",
                ]
            ],
            use_container_width=True,
        )

        fig_seg = px.scatter(
            artifacts.customer_segments_df,
            x="avg_resolution_hours",
            y="avg_csat",
            color="segment_name",
            size="ticket_count",
            hover_data=["customer_name", "primary_product", "primary_channel"],
            title="Customer Clusters: Resolution Time vs Satisfaction",
        )
        st.plotly_chart(fig_seg, use_container_width=True)

    with tab_decisions:
        st.subheader("Improve Support Decisions (Step K)")
        for d in artifacts.decisions:
            badge = "🔴" if d["severity"] == "High" else "🟠"
            with st.container(border=True):
                st.markdown(f"#### {badge} [{d['category']}] {d['title']}")
                st.write(f"**Evidence:** {d['evidence']}")
                st.write(f"**Action:** {d['action']}")

        st.markdown("#### Prioritized Open & Pending Ticket Risk Queue")
        if len(artifacts.open_ticket_predictions) > 0:
            st.dataframe(
                artifacts.open_ticket_predictions[
                    [
                        "ticket_id",
                        "customer_name",
                        "product_purchased",
                        "ticket_type",
                        "ticket_channel",
                        "ticket_priority",
                        "ticket_status",
                        "predicted_resolution_hours",
                        "predicted_csat",
                        "sla_risk",
                    ]
                ].head(30),
                use_container_width=True,
            )
        else:
            st.success("No Open or Pending tickets currently in queue.")


if __name__ == "__main__":
    main()
