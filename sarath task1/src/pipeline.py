"""End-to-end Customer Support Ticket ML Pipeline.

Implements the flowchart workflow:
- F: Prepare and Analyze Data
- H: Predict Customer Satisfaction (CSAT rating 1-5)
- I: Predict Ticket Resolution Time (hours)
- J: Segment Customers (K-Means on ticket patterns & satisfaction)
- K: Improve Support Decisions (SLA alerts, risk scoring, operational actions)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URGENCY_KEYWORDS = (
    "urgent",
    "blocking",
    "cannot proceed",
    "deadline",
    "crash",
    "locked out",
    "failed",
    "error",
    "double",
    "impacted",
)

CSAT_CATEGORICAL_FEATURES = [
    "customer_gender",
    "product_purchased",
    "ticket_type",
    "ticket_channel",
    "ticket_priority",
    "ticket_status",
    "resolution",
]

CSAT_NUMERIC_FEATURES = [
    "customer_age",
    "days_since_purchase",
    "first_response_time_hours",
    "time_to_resolution_hours",
    "subject_length",
    "description_length",
    "urgency_score",
]

RESOLUTION_CATEGORICAL_FEATURES = [
    "customer_gender",
    "product_purchased",
    "ticket_type",
    "ticket_channel",
    "ticket_priority",
]

RESOLUTION_NUMERIC_FEATURES = [
    "customer_age",
    "days_since_purchase",
    "first_response_time_hours",
    "subject_length",
    "description_length",
    "urgency_score",
]

SEGMENT_FEATURES = [
    "ticket_count",
    "avg_csat",
    "avg_resolution_hours",
    "avg_first_response_hours",
    "high_priority_ratio",
    "tech_bug_ratio",
    "billing_refund_ratio",
]


@dataclass
class PipelineArtifacts:
    """Container for trained models, metrics, segments, and decision insights."""

    prepared_df: pd.DataFrame
    csat_model: Pipeline
    csat_metrics: dict[str, Any]
    csat_feature_importance: list[dict[str, Any]]
    resolution_model: Pipeline
    resolution_metrics: dict[str, Any]
    resolution_feature_importance: list[dict[str, Any]]
    segmentation_pipeline: Pipeline
    customer_segments_df: pd.DataFrame
    segment_profiles: list[dict[str, Any]]
    segmentation_silhouette: float
    open_ticket_predictions: pd.DataFrame
    decisions: list[dict[str, Any]]


def compute_urgency_score(text: str) -> int:
    """Count urgency-related signal terms in subject/description text."""
    lower = str(text or "").lower()
    return sum(1 for kw in URGENCY_KEYWORDS if kw in lower)


def prepare_ticket_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Step F: Clean missing values, parse dates, and engineer text/SLA features."""
    df = raw_df.copy()

    # Ensure required columns exist with safe fallbacks
    text_cols = [
        "customer_name",
        "customer_email",
        "customer_gender",
        "product_purchased",
        "ticket_id",
        "ticket_type",
        "ticket_subject",
        "ticket_description",
        "ticket_channel",
        "ticket_priority",
        "ticket_status",
        "resolution",
    ]
    for col in text_cols:
        if col not in df.columns:
            df[col] = "Unknown"
        else:
            df[col] = df[col].fillna("Pending / Unresolved" if col == "resolution" else "Unknown").astype(str)

    for num_col in [
        "customer_age",
        "first_response_time_hours",
        "time_to_resolution_hours",
        "customer_satisfaction_rating",
    ]:
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
        else:
            df[num_col] = np.nan

    # Impute demographic missing values cleanly
    median_age = df["customer_age"].median()
    df["customer_age"] = df["customer_age"].fillna(35.0 if pd.isna(median_age) else float(median_age))

    # Dates & tenure feature
    purchase_dt = pd.to_datetime(df.get("purchase_date"), errors="coerce")
    created_dt = pd.to_datetime(df.get("created_at"), errors="coerce")
    if created_dt.isna().all():
        created_dt = pd.Timestamp("2026-11-15")
    if purchase_dt.isna().all():
        purchase_dt = created_dt - pd.Timedelta(days=90)

    df["purchase_date_dt"] = purchase_dt.fillna(created_dt.min() - pd.Timedelta(days=60))
    df["created_at_dt"] = created_dt.fillna(created_dt.median())
    days_owned = (df["created_at_dt"] - df["purchase_date_dt"]).dt.days
    df["days_since_purchase"] = np.clip(days_owned.fillna(60), 0, 3650).astype(float)

    # Text features from C2 (Subject and description)
    df["subject_length"] = df["ticket_subject"].str.len().astype(float)
    df["description_length"] = df["ticket_description"].str.len().astype(float)
    combined_text = df["ticket_subject"] + " " + df["ticket_description"]
    df["urgency_score"] = combined_text.map(compute_urgency_score).astype(float)

    df["is_resolved"] = (
        df["ticket_status"].isin(["Resolved", "Closed"])
        & df["time_to_resolution_hours"].notna()
        & df["customer_satisfaction_rating"].notna()
    )

    return df


def _build_preprocessor(categorical_cols: list[str], numeric_cols: list[str]) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for mixed tabular features."""
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, categorical_cols),
            ("num", num_pipe, numeric_cols),
        ]
    )


def _aggregate_feature_importance(
    pipeline: Pipeline,
    categorical_cols: list[str],
    numeric_cols: list[str],
) -> list[dict[str, Any]]:
    """Roll one-hot encoded importances back up to parent column names."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    model: RandomForestRegressor = pipeline.named_steps["model"]
    importances = model.feature_importances_

    cat_encoder: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_feature_names = list(cat_encoder.get_feature_names_out(categorical_cols))

    grouped: dict[str, float] = {col: 0.0 for col in categorical_cols + numeric_cols}

    # Map one-hot columns back to their original categorical feature
    idx = 0
    for col, categories in zip(categorical_cols, cat_encoder.categories_):
        n_cats = len(categories)
        grouped[col] += float(np.sum(importances[idx : idx + n_cats]))
        idx += n_cats

    for col in numeric_cols:
        if idx < len(importances):
            grouped[col] += float(importances[idx])
            idx += 1

    ranked = sorted(
        [{"feature": k, "importance": round(v, 4)} for k, v in grouped.items()],
        key=lambda item: item["importance"],
        reverse=True,
    )
    return ranked


def train_csat_model(
    df_prepared: pd.DataFrame, random_state: int = 42
) -> tuple[Pipeline, dict[str, Any], list[dict[str, Any]]]:
    """Step H: Train and evaluate Customer Satisfaction (CSAT) prediction model."""
    train_df = df_prepared[df_prepared["customer_satisfaction_rating"].notna()].copy()
    feature_cols = CSAT_CATEGORICAL_FEATURES + CSAT_NUMERIC_FEATURES
    X = train_df[feature_cols]
    y = train_df["customer_satisfaction_rating"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    pipe = Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor(CSAT_CATEGORICAL_FEATURES, CSAT_NUMERIC_FEATURES)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=160,
                    max_depth=14,
                    min_samples_leaf=3,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)

    preds = np.clip(pipe.predict(X_test), 1.0, 5.0)
    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = float(r2_score(y_test, preds))
    within_half_star = float(np.mean(np.abs(y_test - preds) <= 0.65))
    within_one_star = float(np.mean(np.abs(y_test - preds) <= 1.0))

    metrics = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "r2": round(r2, 3),
        "within_half_star_pct": round(within_half_star * 100, 1),
        "within_one_star_pct": round(within_one_star * 100, 1),
    }
    importance = _aggregate_feature_importance(pipe, CSAT_CATEGORICAL_FEATURES, CSAT_NUMERIC_FEATURES)
    return pipe, metrics, importance


def train_resolution_time_model(
    df_prepared: pd.DataFrame, random_state: int = 42
) -> tuple[Pipeline, dict[str, Any], list[dict[str, Any]]]:
    """Step I: Train and evaluate Ticket Resolution Time prediction model."""
    train_df = df_prepared[df_prepared["time_to_resolution_hours"].notna()].copy()
    feature_cols = RESOLUTION_CATEGORICAL_FEATURES + RESOLUTION_NUMERIC_FEATURES
    X = train_df[feature_cols]
    y = train_df["time_to_resolution_hours"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    pipe = Pipeline(
        steps=[
            (
                "preprocessor",
                _build_preprocessor(RESOLUTION_CATEGORICAL_FEATURES, RESOLUTION_NUMERIC_FEATURES),
            ),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=160,
                    max_depth=14,
                    min_samples_leaf=3,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)

    preds = np.clip(pipe.predict(X_test), 0.1, 240.0)
    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = float(r2_score(y_test, preds))
    # SLA threshold agreement (<= 24h vs > 24h)
    sla_acc = float(np.mean((y_test <= 24.0) == (preds <= 24.0)))

    metrics = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "mae_hours": round(mae, 2),
        "rmse_hours": round(rmse, 2),
        "r2": round(r2, 3),
        "sla_24h_accuracy_pct": round(sla_acc * 100, 1),
    }
    importance = _aggregate_feature_importance(
        pipe, RESOLUTION_CATEGORICAL_FEATURES, RESOLUTION_NUMERIC_FEATURES
    )
    return pipe, metrics, importance


def _label_segment_profiles(profiles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign descriptive names and strategic actions to customer clusters dynamically."""
    remaining = list(profiles)
    assigned: dict[int, tuple[str, str]] = {}

    if len(remaining) >= 1:
        # Lowest CSAT cluster -> At-Risk Friction Segment
        at_risk = min(remaining, key=lambda p: p["avg_csat"])
        assigned[at_risk["cluster_id"]] = (
            "At-Risk Friction Seekers",
            "Trigger proactive escalation & SLA fast-track when tickets arrive.",
        )
        remaining = [p for p in remaining if p["cluster_id"] != at_risk["cluster_id"]]

    if len(remaining) >= 1:
        # Highest CSAT & fastest resolution -> Smooth Self-Service Loyalists
        loyal = max(remaining, key=lambda p: p["avg_csat"] - 0.04 * p["avg_resolution_hours"])
        assigned[loyal["cluster_id"]] = (
            "Satisfied Fast-Track Loyalists",
            "Maintain low-friction chat/self-service & invite to advocacy/NPS programs.",
        )
        remaining = [p for p in remaining if p["cluster_id"] != loyal["cluster_id"]]

    if len(remaining) >= 1:
        # Highest tech/bug ratio -> Complex Technical Accounts
        tech = max(remaining, key=lambda p: p["tech_bug_ratio"])
        assigned[tech["cluster_id"]] = (
            "Complex Technical Escalators",
            "Route directly to Tier-2 engineering support & offer onboarding clinics.",
        )
        remaining = [p for p in remaining if p["cluster_id"] != tech["cluster_id"]]

    for extra_idx, p in enumerate(remaining):
        if p["billing_refund_ratio"] >= 0.35:
            assigned[p["cluster_id"]] = (
                "Billing & Renewal Sensitive",
                "Simplify invoice clarity & automate instant refund status updates.",
            )
        else:
            assigned[p["cluster_id"]] = (
                f"Balanced Multi-Channel Segment {extra_idx + 1}",
                "Monitor response times and balance workload across queues.",
            )

    for p in profiles:
        name, action = assigned[p["cluster_id"]]
        p["segment_name"] = name
        p["recommended_action"] = action

    return sorted(profiles, key=lambda p: p["avg_csat"], reverse=True)


def segment_customers(
    df_prepared: pd.DataFrame, n_clusters: int = 4, random_state: int = 42
) -> tuple[Pipeline, pd.DataFrame, list[dict[str, Any]], float]:
    """Step J: Group customers by ticket patterns and satisfaction using K-Means."""
    df = df_prepared.copy()
    df["is_high_priority"] = df["ticket_priority"].isin(["High", "Critical"]).astype(float)
    df["is_tech_bug"] = df["ticket_type"].isin(["Technical Issue", "Product Bug"]).astype(float)
    df["is_billing_refund"] = df["ticket_type"].isin(["Billing Inquiry", "Refund Request"]).astype(float)

    global_csat = float(df["customer_satisfaction_rating"].median())
    global_res = float(df["time_to_resolution_hours"].median())
    global_frt = float(df["first_response_time_hours"].median())

    cust_df = (
        df.groupby(["customer_email", "customer_name"], as_index=False)
        .agg(
            ticket_count=("ticket_id", "count"),
            avg_csat=("customer_satisfaction_rating", "mean"),
            avg_resolution_hours=("time_to_resolution_hours", "mean"),
            avg_first_response_hours=("first_response_time_hours", "mean"),
            high_priority_ratio=("is_high_priority", "mean"),
            tech_bug_ratio=("is_tech_bug", "mean"),
            billing_refund_ratio=("is_billing_refund", "mean"),
            primary_product=("product_purchased", lambda s: s.mode().iloc[0]),
            primary_channel=("ticket_channel", lambda s: s.mode().iloc[0]),
        )
    )

    cust_df["avg_csat"] = cust_df["avg_csat"].fillna(global_csat)
    cust_df["avg_resolution_hours"] = cust_df["avg_resolution_hours"].fillna(global_res)
    cust_df["avg_first_response_hours"] = cust_df["avg_first_response_hours"].fillna(global_frt)

    k = min(n_clusters, max(2, len(cust_df) - 1))
    seg_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=k, random_state=random_state, n_init=10)),
        ]
    )
    X_seg = cust_df[SEGMENT_FEATURES]
    labels = seg_pipe.fit_predict(X_seg)
    cust_df["cluster_id"] = labels

    X_scaled = seg_pipe.named_steps["scaler"].transform(
        seg_pipe.named_steps["imputer"].transform(X_seg)
    )
    sil_score = float(silhouette_score(X_scaled, labels)) if len(cust_df) > k else 0.0

    profiles = []
    for cid, grp in cust_df.groupby("cluster_id"):
        profiles.append(
            {
                "cluster_id": int(cid),
                "customer_count": int(len(grp)),
                "share_pct": round(len(grp) / len(cust_df) * 100, 1),
                "avg_tickets": round(float(grp["ticket_count"].mean()), 2),
                "avg_csat": round(float(grp["avg_csat"].mean()), 2),
                "avg_resolution_hours": round(float(grp["avg_resolution_hours"].mean()), 1),
                "avg_first_response_hours": round(float(grp["avg_first_response_hours"].mean()), 2),
                "high_priority_ratio": round(float(grp["high_priority_ratio"].mean()), 3),
                "tech_bug_ratio": round(float(grp["tech_bug_ratio"].mean()), 3),
                "billing_refund_ratio": round(float(grp["billing_refund_ratio"].mean()), 3),
                "top_product": str(grp["primary_product"].mode().iloc[0]),
            }
        )

    profiles = _label_segment_profiles(profiles)
    name_map = {p["cluster_id"]: p["segment_name"] for p in profiles}
    cust_df["segment_name"] = cust_df["cluster_id"].map(name_map)

    return seg_pipe, cust_df, profiles, round(sil_score, 3)


def score_open_tickets_and_decide(
    df_prepared: pd.DataFrame,
    csat_model: Pipeline,
    resolution_model: Pipeline,
    segment_profiles: list[dict[str, Any]],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Step K: Predict outcomes on open/pending tickets and produce decision actions."""
    open_df = df_prepared[df_prepared["ticket_status"].isin(["Open", "Pending"])].copy()

    if len(open_df) > 0:
        res_features = RESOLUTION_CATEGORICAL_FEATURES + RESOLUTION_NUMERIC_FEATURES
        pred_res = np.clip(resolution_model.predict(open_df[res_features]), 0.2, 160.0)
        open_df["predicted_resolution_hours"] = np.round(pred_res, 2)

        # Populate projected resolution hours & FRT median for CSAT prediction
        csat_input = open_df.copy()
        median_frt = float(df_prepared["first_response_time_hours"].median())
        csat_input["first_response_time_hours"] = csat_input["first_response_time_hours"].fillna(median_frt)
        csat_input["time_to_resolution_hours"] = open_df["predicted_resolution_hours"]
        csat_features = CSAT_CATEGORICAL_FEATURES + CSAT_NUMERIC_FEATURES
        pred_csat = np.clip(csat_model.predict(csat_input[csat_features]), 1.0, 5.0)
        open_df["predicted_csat"] = np.round(pred_csat, 2)

        open_df["sla_risk"] = np.where(
            (open_df["predicted_csat"] <= 3.0) | (open_df["predicted_resolution_hours"] >= 24.0),
            "High Risk",
            np.where(open_df["predicted_resolution_hours"] >= 14.0, "Medium Risk", "On Track"),
        )
        open_df = open_df.sort_values(
            by=["predicted_csat", "predicted_resolution_hours"], ascending=[True, False]
        )

    # Generate executive & operational support decisions
    resolved = df_prepared[df_prepared["is_resolved"]]
    channel_stats = resolved.groupby("ticket_channel", as_index=False).agg(
        avg_frt=("first_response_time_hours", "mean"),
        avg_csat=("customer_satisfaction_rating", "mean"),
        count=("ticket_id", "count"),
    )
    slowest_channel = channel_stats.sort_values("avg_frt", ascending=False).iloc[0]

    type_stats = resolved.groupby("ticket_type", as_index=False).agg(
        avg_res=("time_to_resolution_hours", "mean"),
        avg_csat=("customer_satisfaction_rating", "mean"),
    )
    slowest_type = type_stats.sort_values("avg_res", ascending=False).iloc[0]

    product_stats = resolved.groupby("product_purchased", as_index=False).agg(
        avg_csat=("customer_satisfaction_rating", "mean"),
        avg_res=("time_to_resolution_hours", "mean"),
    )
    lowest_prod = product_stats.sort_values("avg_csat", ascending=True).iloc[0]

    at_risk_seg = min(segment_profiles, key=lambda p: p["avg_csat"])
    high_risk_open_count = int((open_df["sla_risk"] == "High Risk").sum()) if len(open_df) > 0 else 0

    decisions = [
        {
            "category": "SLA & Channel Routing",
            "severity": "High",
            "title": f"Reduce First Response Delay on {slowest_channel['ticket_channel']}",
            "evidence": (
                f"{slowest_channel['ticket_channel']} averages {slowest_channel['avg_frt']:.1f}h "
                f"first response ({slowest_channel['avg_csat']:.2f} CSAT across {int(slowest_channel['count'])} tickets)."
            ),
            "action": "Shift 20% of triage capacity during peak hours and enable automated acknowledgment templates.",
        },
        {
            "category": "Resolution Bottleneck",
            "severity": "High",
            "title": f"Create Tier-2 Fast Lane for {slowest_type['ticket_type']}",
            "evidence": (
                f"{slowest_type['ticket_type']} tickets average {slowest_type['avg_res']:.1f}h to resolve "
                f"with {slowest_type['avg_csat']:.2f} average CSAT."
            ),
            "action": "Auto-attach diagnostic logs at intake and route directly to specialist pods.",
        },
        {
            "category": "Customer Retention",
            "severity": "Medium",
            "title": f"Proactive Outreach for '{at_risk_seg['segment_name']}'",
            "evidence": (
                f"{at_risk_seg['customer_count']} customers ({at_risk_seg['share_pct']}%) average "
                f"{at_risk_seg['avg_csat']:.2f} CSAT and {at_risk_seg['avg_resolution_hours']:.1f}h resolution."
            ),
            "action": at_risk_seg["recommended_action"],
        },
        {
            "category": "Product Quality & Queue Triage",
            "severity": "Medium",
            "title": f"Inspect {lowest_prod['product_purchased']} Ticket Drivers & {high_risk_open_count} At-Risk Open Tickets",
            "evidence": (
                f"{lowest_prod['product_purchased']} has the lowest CSAT ({lowest_prod['avg_csat']:.2f}); "
                f"{high_risk_open_count} open/pending tickets currently breach risk thresholds."
            ),
            "action": "Prioritize open tickets flagged 'High Risk' in today's queue and publish top-issue KB guides.",
        },
    ]

    return open_df, decisions


def predict_single_ticket(
    ticket_input: dict[str, Any],
    csat_model: Pipeline,
    resolution_model: Pipeline,
) -> dict[str, Any]:
    """Run live predictions for a single ticket (used by Streamlit & tests)."""
    subject = str(ticket_input.get("ticket_subject", ""))
    description = str(ticket_input.get("ticket_description", ""))
    urgency = compute_urgency_score(f"{subject} {description}")

    base_row = {
        "customer_age": float(ticket_input.get("customer_age", 34)),
        "customer_gender": str(ticket_input.get("customer_gender", "Female")),
        "product_purchased": str(ticket_input.get("product_purchased", "CloudSync Pro")),
        "days_since_purchase": float(ticket_input.get("days_since_purchase", 120)),
        "ticket_type": str(ticket_input.get("ticket_type", "Technical Issue")),
        "ticket_channel": str(ticket_input.get("ticket_channel", "Email")),
        "ticket_priority": str(ticket_input.get("ticket_priority", "Medium")),
        "ticket_status": str(ticket_input.get("ticket_status", "Resolved")),
        "resolution": str(ticket_input.get("resolution", "Configuration Updated")),
        "first_response_time_hours": float(ticket_input.get("first_response_time_hours", 2.5)),
        "subject_length": float(len(subject)),
        "description_length": float(len(description)),
        "urgency_score": float(urgency),
    }

    res_df = pd.DataFrame([base_row])[RESOLUTION_CATEGORICAL_FEATURES + RESOLUTION_NUMERIC_FEATURES]
    predicted_res = float(np.clip(resolution_model.predict(res_df)[0], 0.2, 160.0))

    # Allow caller to override time_to_resolution_hours or use predicted resolution time
    base_row["time_to_resolution_hours"] = float(
        ticket_input.get("time_to_resolution_hours", predicted_res)
    )
    csat_df = pd.DataFrame([base_row])[CSAT_CATEGORICAL_FEATURES + CSAT_NUMERIC_FEATURES]
    predicted_csat = float(np.clip(csat_model.predict(csat_df)[0], 1.0, 5.0))

    if predicted_csat <= 2.8 or predicted_res >= 24.0:
        risk_level = "High Risk"
        recommendation = "Escalate immediately to senior specialist and send proactive ETA update."
    elif predicted_csat <= 3.7 or predicted_res >= 12.0:
        risk_level = "Moderate Risk"
        recommendation = "Assign to standard SLA queue with mid-way customer check-in."
    else:
        risk_level = "Low Risk"
        recommendation = "Standard automated workflow; likely high customer satisfaction."

    return {
        "predicted_resolution_hours": round(predicted_res, 2),
        "predicted_csat": round(predicted_csat, 2),
        "urgency_score": urgency,
        "risk_level": risk_level,
        "recommendation": recommendation,
    }


def run_full_pipeline(df_raw: pd.DataFrame, n_clusters: int = 4) -> PipelineArtifacts:
    """Execute the complete A -> K pipeline on a raw ticket DataFrame."""
    prepared_df = prepare_ticket_data(df_raw)
    csat_model, csat_metrics, csat_imp = train_csat_model(prepared_df)
    res_model, res_metrics, res_imp = train_resolution_time_model(prepared_df)
    seg_pipe, cust_df, seg_profiles, sil_score = segment_customers(prepared_df, n_clusters=n_clusters)
    open_preds, decisions = score_open_tickets_and_decide(
        prepared_df, csat_model, res_model, seg_profiles
    )

    return PipelineArtifacts(
        prepared_df=prepared_df,
        csat_model=csat_model,
        csat_metrics=csat_metrics,
        csat_feature_importance=csat_imp,
        resolution_model=res_model,
        resolution_metrics=res_metrics,
        resolution_feature_importance=res_imp,
        segmentation_pipeline=seg_pipe,
        customer_segments_df=cust_df,
        segment_profiles=seg_profiles,
        segmentation_silhouette=sil_score,
        open_ticket_predictions=open_preds,
        decisions=decisions,
    )


def export_artifacts(artifacts: PipelineArtifacts, models_dir: Path) -> dict[str, Any]:
    """Save trained models (.joblib) and aggregated insights JSON for web prototypes."""
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts.csat_model, models_dir / "csat_model.joblib")
    joblib.dump(artifacts.resolution_model, models_dir / "resolution_time_model.joblib")
    joblib.dump(artifacts.segmentation_pipeline, models_dir / "segmentation_model.joblib")

    df = artifacts.prepared_df
    resolved = df[df["is_resolved"]]

    def _group_summary(col: str) -> list[dict[str, Any]]:
        grp = (
            df.groupby(col, as_index=False)
            .agg(
                tickets=("ticket_id", "count"),
                avg_csat=("customer_satisfaction_rating", "mean"),
                avg_frt=("first_response_time_hours", "mean"),
                avg_res=("time_to_resolution_hours", "mean"),
            )
            .sort_values("tickets", ascending=False)
        )
        records = []
        for _, r in grp.iterrows():
            records.append(
                {
                    "label": str(r[col]),
                    "tickets": int(r["tickets"]),
                    "avg_csat": round(float(r["avg_csat"]), 2) if pd.notna(r["avg_csat"]) else None,
                    "avg_frt": round(float(r["avg_frt"]), 2) if pd.notna(r["avg_frt"]) else None,
                    "avg_res": round(float(r["avg_res"]), 2) if pd.notna(r["avg_res"]) else None,
                }
            )
        return records

    # CSAT rating histogram (1..5)
    csat_dist = (
        resolved["customer_satisfaction_rating"]
        .round()
        .astype(int)
        .value_counts()
        .reindex([1, 2, 3, 4, 5], fill_value=0)
    )

    open_preview = []
    if len(artifacts.open_ticket_predictions) > 0:
        cols = [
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
        open_preview = artifacts.open_ticket_predictions[cols].head(20).to_dict(orient="records")

    summary = {
        "kpis": {
            "total_tickets": int(len(df)),
            "resolved_tickets": int(len(resolved)),
            "open_pending_tickets": int(len(df) - len(resolved)),
            "unique_customers": int(df["customer_email"].nunique()),
            "avg_csat": round(float(resolved["customer_satisfaction_rating"].mean()), 2),
            "avg_first_response_hours": round(float(df["first_response_time_hours"].mean()), 2),
            "avg_resolution_hours": round(float(resolved["time_to_resolution_hours"].mean()), 2),
            "sla_within_24h_pct": round(
                float((resolved["time_to_resolution_hours"] <= 24.0).mean() * 100), 1
            ),
        },
        "csat_distribution": {str(k): int(v) for k, v in csat_dist.items()},
        "by_channel": _group_summary("ticket_channel"),
        "by_type": _group_summary("ticket_type"),
        "by_priority": _group_summary("ticket_priority"),
        "by_product": _group_summary("product_purchased"),
        "by_status": _group_summary("ticket_status"),
        "models": {
            "csat": {
                "metrics": artifacts.csat_metrics,
                "feature_importance": artifacts.csat_feature_importance,
            },
            "resolution_time": {
                "metrics": artifacts.resolution_metrics,
                "feature_importance": artifacts.resolution_feature_importance,
            },
            "segmentation": {
                "silhouette_score": artifacts.segmentation_silhouette,
                "profiles": artifacts.segment_profiles,
            },
        },
        "open_ticket_risk_queue": open_preview,
        "decisions": artifacts.decisions,
    }

    (models_dir / "insights_export.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    web_dir = models_dir.parent / "web_prototype"
    if web_dir.exists():
        (web_dir / "data_bundle.js").write_text(
            "window.SUPPORT_INSIGHTS = " + json.dumps(summary, indent=2) + ";\n",
            encoding="utf-8",
        )
    return summary


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_path = root / "data" / "customer_support_tickets.csv"
    models_dir = root / "models"

    df_raw = pd.read_csv(data_path)
    artifacts = run_full_pipeline(df_raw)
    summary = export_artifacts(artifacts, models_dir)

    print("Pipeline run complete:")
    print(f"  Tickets: {summary['kpis']['total_tickets']} | Resolved: {summary['kpis']['resolved_tickets']}")
    print(f"  CSAT Model R2={summary['models']['csat']['metrics']['r2']} MAE={summary['models']['csat']['metrics']['mae']}")
    print(
        f"  Resolution Model R2={summary['models']['resolution_time']['metrics']['r2']} "
        f"MAE={summary['models']['resolution_time']['metrics']['mae_hours']}h"
    )
    print(
        f"  Customer Segments: {len(summary['models']['segmentation']['profiles'])} "
        f"(Silhouette={summary['models']['segmentation']['silhouette_score']})"
    )


if __name__ == "__main__":
    main()
