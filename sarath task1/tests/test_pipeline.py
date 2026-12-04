"""Automated verification tests for dataset generation, ML pipeline, and exports."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.generate_data import generate_dataset
from src.pipeline import (
    export_artifacts,
    predict_single_ticket,
    prepare_ticket_data,
    run_full_pipeline,
)


def test_dataset_schema_and_flowchart_fields() -> None:
    df = generate_dataset(num_tickets=300, seed=7)
    required_cols = {
        "ticket_id",
        "customer_name",
        "customer_email",
        "customer_age",
        "customer_gender",
        "product_purchased",
        "purchase_date",
        "ticket_type",
        "ticket_subject",
        "ticket_description",
        "ticket_channel",
        "ticket_priority",
        "ticket_status",
        "resolution",
        "first_response_time_hours",
        "time_to_resolution_hours",
        "customer_satisfaction_rating",
    }
    assert required_cols.issubset(set(df.columns))
    assert len(df) == 300


def test_end_to_end_pipeline_and_predictions(tmp_path: Path) -> None:
    raw_df = generate_dataset(num_tickets=320, seed=11)
    prepared = prepare_ticket_data(raw_df)
    assert prepared["customer_age"].isna().sum() == 0
    assert (prepared["days_since_purchase"] >= 0).all()

    artifacts = run_full_pipeline(raw_df, n_clusters=4)
    assert len(artifacts.segment_profiles) == 4
    assert 1.0 <= artifacts.csat_metrics["mae"] <= 2.0 or artifacts.csat_metrics["mae"] < 1.0
    assert artifacts.resolution_metrics["r2"] > 0.3
    assert len(artifacts.decisions) >= 3

    pred = predict_single_ticket(
        {
            "product_purchased": "DataBridge",
            "ticket_type": "Product Bug",
            "ticket_channel": "Email",
            "ticket_priority": "Critical",
            "first_response_time_hours": 3.0,
            "ticket_subject": "Crash blocking deadline",
            "ticket_description": "Multiple users impacted and cannot proceed.",
        },
        artifacts.csat_model,
        artifacts.resolution_model,
    )
    assert 1.0 <= pred["predicted_csat"] <= 5.0
    assert pred["predicted_resolution_hours"] > 0
    assert pred["urgency_score"] >= 2

    models_dir = tmp_path / "models"
    summary = export_artifacts(artifacts, models_dir)
    assert (models_dir / "csat_model.joblib").exists()
    assert (models_dir / "resolution_time_model.joblib").exists()
    assert (models_dir / "segmentation_model.joblib").exists()
    assert (models_dir / "insights_export.json").exists()
    parsed = json.loads((models_dir / "insights_export.json").read_text(encoding="utf-8"))
    assert parsed["kpis"]["total_tickets"] == summary["kpis"]["total_tickets"]
