"""Synthetic Customer Support Ticket Dataset generator.

Generates realistic ticket records matching all nodes of the analytics flowchart:
- Customer & Product Details (name, email, age, gender, product, purchase date)
- Ticket Information (id, type, subject, description, channel, priority, status)
- Support Outcome (resolution, first response time, time to resolution)
- Service Experience Metrics (customer satisfaction rating)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

FIRST_NAMES = [
    "Aarav", "Sophia", "Liam", "Priya", "Noah", "Ananya", "Ethan", "Maya",
    "Lucas", "Diya", "Oliver", "Zara", "Mateo", "Neha", "Elijah", "Chloe",
    "Rohan", "Isabella", "Benjamin", "Kavya", "Daniel", "Elena", "Vikram", "Grace",
]

LAST_NAMES = [
    "Sharma", "Patel", "Johnson", "Williams", "Brown", "Garcia", "Miller", "Davis",
    "Nair", "Reddy", "Martinez", "Wilson", "Anderson", "Thomas", "Taylor", "Moore",
    "Iyer", "Mehta", "Clark", "Lewis", "Walker", "Hall", "Allen", "Young",
]

GENDERS = ["Female", "Male", "Non-binary", "Prefer not to say"]
GENDER_WEIGHTS = [0.46, 0.46, 0.05, 0.03]

PRODUCTS = [
    "CloudSync Pro",
    "SmartHub X2",
    "SecureVault",
    "AnalyticsSuite",
    "MobileConnect",
    "DataBridge",
]

TICKET_TYPES = [
    "Technical Issue",
    "Billing Inquiry",
    "Refund Request",
    "Product Bug",
    "Account Access",
    "Feature Request",
]

CHANNELS = ["Email", "Live Chat", "Phone", "Social Media", "Web Portal"]
CHANNEL_WEIGHTS = [0.32, 0.28, 0.18, 0.08, 0.14]

PRIORITIES = ["Low", "Medium", "High", "Critical"]
PRIORITY_WEIGHTS = [0.22, 0.41, 0.25, 0.12]

SUBJECT_TEMPLATES = {
    "Technical Issue": [
        "Unable to sync {product} across devices",
        "Connection timeout error on {product}",
        "Slow performance after latest {product} update",
        "Integration failure with {product} API",
    ],
    "Billing Inquiry": [
        "Unexpected charge on {product} invoice",
        "Need tax receipt for {product} subscription",
        "Question about {product} renewal pricing",
        "Duplicate billing entry for {product}",
    ],
    "Refund Request": [
        "Requesting refund for {product} annual plan",
        "Charged after canceling {product} trial",
        "Product {product} did not meet requirements - refund",
        "Accidental double purchase of {product}",
    ],
    "Product Bug": [
        "Crash when exporting report in {product}",
        "Dashboard widgets fail to load in {product}",
        "Broken notification alerts on {product}",
        "Data mismatch in {product} summary view",
    ],
    "Account Access": [
        "Locked out of {product} admin account",
        "Two-factor authentication code not arriving for {product}",
        "Password reset link expired for {product}",
        "Role permissions missing in {product}",
    ],
    "Feature Request": [
        "Add bulk CSV export to {product}",
        "Request dark mode and custom alerts in {product}",
        "Support webhook retries in {product}",
        "Custom dashboard filters for {product}",
    ],
}

URGENT_PHRASES = [
    "This is blocking our entire team workflow and needs urgent attention.",
    "We have an upcoming client deadline and cannot proceed until fixed.",
    "Tried restarting and reinstalling twice with no success.",
    "Multiple users in our organization are impacted right now.",
]

CALM_PHRASES = [
    "Whenever your team has a moment, please share guidance on next steps.",
    "Looking for clarification or documentation on how to configure this.",
    "Not urgent, just wanted to flag this behavior for your support team.",
    "Appreciate your help checking our account records for this item.",
]

RESOLUTION_LABELS = [
    "Resolved - First Contact",
    "Configuration Updated",
    "Patch / Bugfix Applied",
    "Refund / Credit Processed",
    "Escalated & Resolved",
    "Workaround Provided",
]


def _build_customer_pool(rng: np.random.Generator, num_customers: int) -> pd.DataFrame:
    """Create a pool of recurring customers so segmentation finds real multi-ticket patterns."""
    records = []
    # Assign latent customer archetypes to make segmentation meaningful
    archetypes = rng.choice(
        ["steady_loyal", "tech_heavy", "billing_sensitive", "high_touch_enterprise"],
        size=num_customers,
        p=[0.38, 0.25, 0.20, 0.17],
    )
    for idx in range(num_customers):
        first = rng.choice(FIRST_NAMES)
        last = rng.choice(LAST_NAMES)
        name = f"{first} {last}"
        domain = rng.choice(["example.com", "northstar.io", "cloudmail.net", "enterprise.org"])
        email = f"{first.lower()}.{last.lower()}{idx}@{domain}"
        age = int(np.clip(rng.normal(37, 11), 19, 74))
        gender = str(rng.choice(GENDERS, p=GENDER_WEIGHTS))
        primary_product = str(rng.choice(PRODUCTS))
        records.append(
            {
                "customer_idx": idx,
                "customer_name": name,
                "customer_email": email,
                "customer_age": age,
                "customer_gender": gender,
                "primary_product": primary_product,
                "archetype": archetypes[idx],
            }
        )
    return pd.DataFrame(records)


def generate_dataset(num_tickets: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic customer support ticket dataset."""
    rng = np.random.default_rng(seed)
    num_customers = max(250, num_tickets // 3)
    customers = _build_customer_pool(rng, num_customers)

    base_date = datetime(2026, 11, 15)
    rows = []

    for i in range(1, num_tickets + 1):
        cust = customers.iloc[int(rng.integers(0, num_customers))]
        archetype = cust["archetype"]

        # Product purchased & purchase date
        if rng.random() < 0.78:
            product = cust["primary_product"]
        else:
            product = str(rng.choice(PRODUCTS))
        days_owned = int(rng.integers(3, 720))
        purchase_dt = base_date - timedelta(days=days_owned + int(rng.integers(1, 30)))

        # Ticket type influenced by customer archetype
        if archetype == "tech_heavy":
            type_probs = [0.34, 0.08, 0.06, 0.30, 0.12, 0.10]
        elif archetype == "billing_sensitive":
            type_probs = [0.10, 0.36, 0.32, 0.08, 0.10, 0.04]
        elif archetype == "high_touch_enterprise":
            type_probs = [0.28, 0.14, 0.08, 0.22, 0.14, 0.14]
        else:
            type_probs = [0.22, 0.20, 0.12, 0.16, 0.18, 0.12]
        ticket_type = str(rng.choice(TICKET_TYPES, p=type_probs))

        channel = str(rng.choice(CHANNELS, p=CHANNEL_WEIGHTS))
        if archetype == "high_touch_enterprise":
            priority = str(rng.choice(PRIORITIES, p=[0.08, 0.32, 0.38, 0.22]))
        else:
            priority = str(rng.choice(PRIORITIES, p=PRIORITY_WEIGHTS))

        # Status: ~88% Resolved/Closed, ~12% Open/Pending
        ticket_status = str(
            rng.choice(["Closed", "Resolved", "Pending", "Open"], p=[0.52, 0.36, 0.07, 0.05])
        )

        subject = str(rng.choice(SUBJECT_TEMPLATES[ticket_type])).format(product=product)
        is_urgent_tone = priority in ("High", "Critical") or (rng.random() < 0.25)
        tail = str(rng.choice(URGENT_PHRASES if is_urgent_tone else CALM_PHRASES))
        description = (
            f"Customer reported '{subject}' via {channel}. "
            f"Product owned for {days_owned} days. {tail}"
        )

        created_at = base_date - timedelta(
            days=int(rng.integers(0, 120)),
            hours=int(rng.integers(0, 24)),
            minutes=int(rng.integers(0, 60)),
        )
        if created_at <= purchase_dt:
            created_at = purchase_dt + timedelta(days=int(rng.integers(1, 15)))

        # First response time (hours)
        channel_frt_base = {
            "Live Chat": 0.4,
            "Phone": 0.3,
            "Social Media": 2.4,
            "Web Portal": 4.5,
            "Email": 6.2,
        }[channel]
        priority_frt_mult = {
            "Critical": 0.35,
            "High": 0.65,
            "Medium": 1.0,
            "Low": 1.45,
        }[priority]
        first_response_hours = float(
            np.round(
                np.clip(
                    rng.gamma(shape=2.2, scale=(channel_frt_base * priority_frt_mult) / 2.2),
                    0.08,
                    48.0,
                ),
                2,
            )
        )

        # Time to resolution (hours) for resolved/closed tickets
        type_res_base = {
            "Account Access": 3.5,
            "Billing Inquiry": 5.5,
            "Refund Request": 11.0,
            "Feature Request": 18.0,
            "Technical Issue": 19.5,
            "Product Bug": 28.0,
        }[ticket_type]
        priority_res_mult = {
            "Critical": 0.62,
            "High": 0.85,
            "Medium": 1.05,
            "Low": 1.30,
        }[priority]
        product_res_mult = {
            "CloudSync Pro": 1.0,
            "SmartHub X2": 1.15,
            "SecureVault": 0.92,
            "AnalyticsSuite": 1.10,
            "MobileConnect": 0.88,
            "DataBridge": 1.25,
        }[product]

        expected_res = (
            first_response_hours * 1.15
            + type_res_base * priority_res_mult * product_res_mult
            + (3.5 if is_urgent_tone else 0.0)
        )
        raw_res_hours = float(
            np.round(
                np.clip(rng.normal(expected_res, expected_res * 0.22), first_response_hours + 0.2, 120.0),
                2,
            )
        )

        # CSAT rating (1 to 5) driven by response speed, resolution time, priority & type
        latent_csat = 4.75
        latent_csat -= 0.045 * first_response_hours
        latent_csat -= 0.032 * raw_res_hours
        if ticket_type in ("Product Bug", "Refund Request"):
            latent_csat -= 0.25
        if channel == "Live Chat":
            latent_csat += 0.22
        elif channel == "Social Media":
            latent_csat -= 0.18
        if archetype == "billing_sensitive" and ticket_type in ("Billing Inquiry", "Refund Request"):
            latent_csat -= 0.30
        if raw_res_hours <= 4.0 and first_response_hours <= 1.5:
            latent_csat += 0.35

        # Resolution label
        if raw_res_hours <= 4.0:
            resolution = "Resolved - First Contact"
        elif ticket_type in ("Billing Inquiry", "Refund Request"):
            resolution = "Refund / Credit Processed" if ticket_type == "Refund Request" else "Configuration Updated"
        elif ticket_type == "Product Bug":
            resolution = "Patch / Bugfix Applied" if rng.random() < 0.65 else "Workaround Provided"
        elif raw_res_hours > 30.0:
            resolution = "Escalated & Resolved"
        else:
            resolution = str(rng.choice(RESOLUTION_LABELS))

        if resolution == "Workaround Provided":
            latent_csat -= 0.35
        elif resolution == "Resolved - First Contact":
            latent_csat += 0.25

        csat_rating = float(np.clip(np.round(latent_csat + rng.normal(0, 0.55)), 1, 5))

        # Apply realistic missingness on Open/Pending tickets & minor missing values for Step F
        if ticket_status in ("Open", "Pending"):
            resolution_val = np.nan
            res_hours_val = np.nan
            csat_val = np.nan
            if ticket_status == "Open" and rng.random() < 0.45:
                frt_val = np.nan
            else:
                frt_val = first_response_hours
        else:
            resolution_val = resolution
            res_hours_val = raw_res_hours
            csat_val = csat_rating
            frt_val = first_response_hours

        # Inject ~2% missing customer_age to exercise data cleaning
        age_val = np.nan if rng.random() < 0.02 else int(cust["customer_age"])

        rows.append(
            {
                "ticket_id": f"TKT-{10000 + i}",
                "customer_name": cust["customer_name"],
                "customer_email": cust["customer_email"],
                "customer_age": age_val,
                "customer_gender": cust["customer_gender"],
                "product_purchased": product,
                "purchase_date": purchase_dt.strftime("%Y-%m-%d"),
                "created_at": created_at.strftime("%Y-%m-%d %H:%M:%S"),
                "ticket_type": ticket_type,
                "ticket_subject": subject,
                "ticket_description": description,
                "ticket_channel": channel,
                "ticket_priority": priority,
                "ticket_status": ticket_status,
                "resolution": resolution_val,
                "first_response_time_hours": frt_val,
                "time_to_resolution_hours": res_hours_val,
                "customer_satisfaction_rating": csat_val,
            }
        )

    df = pd.DataFrame(rows)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic support ticket CSV.")
    parser.add_argument("--rows", type=int, default=1500, help="Number of tickets to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "data" / "customer_support_tickets.csv"),
        help="Output CSV path",
    )
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset(num_tickets=args.rows, seed=args.seed)
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} support tickets -> {out_path}")


if __name__ == "__main__":
    main()
