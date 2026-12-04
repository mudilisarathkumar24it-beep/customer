window.SUPPORT_INSIGHTS = {
  "kpis": {
    "total_tickets": 1500,
    "resolved_tickets": 1326,
    "open_pending_tickets": 174,
    "unique_customers": 468,
    "avg_csat": 3.88,
    "avg_first_response_hours": 2.67,
    "avg_resolution_hours": 20.19,
    "sla_within_24h_pct": 67.8
  },
  "csat_distribution": {
    "1": 4,
    "2": 59,
    "3": 331,
    "4": 626,
    "5": 306
  },
  "by_channel": [
    {
      "label": "Email",
      "tickets": 515,
      "avg_csat": 3.64,
      "avg_frt": 5.42,
      "avg_res": 23.03
    },
    {
      "label": "Live Chat",
      "tickets": 408,
      "avg_csat": 4.26,
      "avg_frt": 0.36,
      "avg_res": 17.47
    },
    {
      "label": "Phone",
      "tickets": 275,
      "avg_csat": 3.99,
      "avg_frt": 0.29,
      "avg_res": 17.55
    },
    {
      "label": "Web Portal",
      "tickets": 188,
      "avg_csat": 3.68,
      "avg_frt": 3.92,
      "avg_res": 22.37
    },
    {
      "label": "Social Media",
      "tickets": 114,
      "avg_csat": 3.73,
      "avg_frt": 2.25,
      "avg_res": 19.76
    }
  ],
  "by_type": [
    {
      "label": "Technical Issue",
      "tickets": 338,
      "avg_csat": 3.9,
      "avg_frt": 2.53,
      "avg_res": 25.12
    },
    {
      "label": "Billing Inquiry",
      "tickets": 299,
      "avg_csat": 4.19,
      "avg_frt": 2.57,
      "avg_res": 10.86
    },
    {
      "label": "Product Bug",
      "tickets": 266,
      "avg_csat": 3.29,
      "avg_frt": 2.7,
      "avg_res": 33.92
    },
    {
      "label": "Refund Request",
      "tickets": 237,
      "avg_csat": 3.72,
      "avg_frt": 2.59,
      "avg_res": 16.71
    },
    {
      "label": "Account Access",
      "tickets": 217,
      "avg_csat": 4.36,
      "avg_frt": 2.98,
      "avg_res": 9.08
    },
    {
      "label": "Feature Request",
      "tickets": 143,
      "avg_csat": 3.87,
      "avg_frt": 2.82,
      "avg_res": 24.79
    }
  ],
  "by_priority": [
    {
      "label": "Medium",
      "tickets": 619,
      "avg_csat": 3.89,
      "avg_frt": 3.02,
      "avg_res": 20.4
    },
    {
      "label": "High",
      "tickets": 421,
      "avg_csat": 3.95,
      "avg_frt": 2.08,
      "avg_res": 18.95
    },
    {
      "label": "Low",
      "tickets": 286,
      "avg_csat": 3.66,
      "avg_frt": 3.6,
      "avg_res": 25.22
    },
    {
      "label": "Critical",
      "tickets": 174,
      "avg_csat": 4.07,
      "avg_frt": 1.34,
      "avg_res": 14.37
    }
  ],
  "by_product": [
    {
      "label": "DataBridge",
      "tickets": 297,
      "avg_csat": 3.77,
      "avg_frt": 2.57,
      "avg_res": 22.98
    },
    {
      "label": "MobileConnect",
      "tickets": 269,
      "avg_csat": 3.94,
      "avg_frt": 2.58,
      "avg_res": 18.31
    },
    {
      "label": "SmartHub X2",
      "tickets": 257,
      "avg_csat": 3.8,
      "avg_frt": 2.79,
      "avg_res": 21.84
    },
    {
      "label": "SecureVault",
      "tickets": 245,
      "avg_csat": 3.98,
      "avg_frt": 2.65,
      "avg_res": 18.38
    },
    {
      "label": "CloudSync Pro",
      "tickets": 238,
      "avg_csat": 3.95,
      "avg_frt": 2.58,
      "avg_res": 18.86
    },
    {
      "label": "AnalyticsSuite",
      "tickets": 194,
      "avg_csat": 3.88,
      "avg_frt": 2.94,
      "avg_res": 20.16
    }
  ],
  "by_status": [
    {
      "label": "Closed",
      "tickets": 740,
      "avg_csat": 3.88,
      "avg_frt": 2.63,
      "avg_res": 20.34
    },
    {
      "label": "Resolved",
      "tickets": 586,
      "avg_csat": 3.89,
      "avg_frt": 2.76,
      "avg_res": 19.99
    },
    {
      "label": "Pending",
      "tickets": 98,
      "avg_csat": null,
      "avg_frt": 2.32,
      "avg_res": null
    },
    {
      "label": "Open",
      "tickets": 76,
      "avg_csat": null,
      "avg_frt": 2.82,
      "avg_res": null
    }
  ],
  "models": {
    "csat": {
      "metrics": {
        "train_rows": 1060,
        "test_rows": 266,
        "mae": 0.505,
        "rmse": 0.616,
        "r2": 0.393,
        "within_half_star_pct": 69.9,
        "within_one_star_pct": 90.2
      },
      "feature_importance": [
        {
          "feature": "time_to_resolution_hours",
          "importance": 0.4867
        },
        {
          "feature": "first_response_time_hours",
          "importance": 0.1157
        },
        {
          "feature": "days_since_purchase",
          "importance": 0.0611
        },
        {
          "feature": "customer_age",
          "importance": 0.0489
        },
        {
          "feature": "ticket_channel",
          "importance": 0.0481
        },
        {
          "feature": "ticket_type",
          "importance": 0.0457
        },
        {
          "feature": "resolution",
          "importance": 0.0416
        },
        {
          "feature": "description_length",
          "importance": 0.041
        },
        {
          "feature": "subject_length",
          "importance": 0.029
        },
        {
          "feature": "product_purchased",
          "importance": 0.0248
        },
        {
          "feature": "ticket_priority",
          "importance": 0.0199
        },
        {
          "feature": "urgency_score",
          "importance": 0.0145
        },
        {
          "feature": "customer_gender",
          "importance": 0.0142
        },
        {
          "feature": "ticket_status",
          "importance": 0.0089
        }
      ]
    },
    "resolution_time": {
      "metrics": {
        "train_rows": 1060,
        "test_rows": 266,
        "mae_hours": 4.07,
        "rmse_hours": 5.84,
        "r2": 0.708,
        "sla_24h_accuracy_pct": 83.1
      },
      "feature_importance": [
        {
          "feature": "ticket_type",
          "importance": 0.5789
        },
        {
          "feature": "first_response_time_hours",
          "importance": 0.2178
        },
        {
          "feature": "ticket_priority",
          "importance": 0.0557
        },
        {
          "feature": "product_purchased",
          "importance": 0.0479
        },
        {
          "feature": "description_length",
          "importance": 0.0235
        },
        {
          "feature": "customer_age",
          "importance": 0.0207
        },
        {
          "feature": "days_since_purchase",
          "importance": 0.0205
        },
        {
          "feature": "subject_length",
          "importance": 0.0125
        },
        {
          "feature": "ticket_channel",
          "importance": 0.0093
        },
        {
          "feature": "urgency_score",
          "importance": 0.0089
        },
        {
          "feature": "customer_gender",
          "importance": 0.0044
        }
      ]
    },
    "segmentation": {
      "silhouette_score": 0.156,
      "profiles": [
        {
          "cluster_id": 2,
          "customer_count": 137,
          "share_pct": 29.3,
          "avg_tickets": 2.37,
          "avg_csat": 4.23,
          "avg_resolution_hours": 13.4,
          "avg_first_response_hours": 1.72,
          "high_priority_ratio": 0.377,
          "tech_bug_ratio": 0.116,
          "billing_refund_ratio": 0.596,
          "top_product": "CloudSync Pro",
          "segment_name": "Satisfied Fast-Track Loyalists",
          "recommended_action": "Maintain low-friction chat/self-service & invite to advocacy/NPS programs."
        },
        {
          "cluster_id": 3,
          "customer_count": 137,
          "share_pct": 29.3,
          "avg_tickets": 2.63,
          "avg_csat": 3.86,
          "avg_resolution_hours": 23.1,
          "avg_first_response_hours": 1.86,
          "high_priority_ratio": 0.49,
          "tech_bug_ratio": 0.74,
          "billing_refund_ratio": 0.074,
          "top_product": "DataBridge",
          "segment_name": "Complex Technical Escalators",
          "recommended_action": "Route directly to Tier-2 engineering support & offer onboarding clinics."
        },
        {
          "cluster_id": 1,
          "customer_count": 150,
          "share_pct": 32.1,
          "avg_tickets": 4.78,
          "avg_csat": 3.82,
          "avg_resolution_hours": 19.9,
          "avg_first_response_hours": 3.06,
          "high_priority_ratio": 0.382,
          "tech_bug_ratio": 0.322,
          "billing_refund_ratio": 0.412,
          "top_product": "DataBridge",
          "segment_name": "Billing & Renewal Sensitive",
          "recommended_action": "Simplify invoice clarity & automate instant refund status updates."
        },
        {
          "cluster_id": 0,
          "customer_count": 44,
          "share_pct": 9.4,
          "avg_tickets": 2.23,
          "avg_csat": 3.09,
          "avg_resolution_hours": 34.4,
          "avg_first_response_hours": 6.79,
          "high_priority_ratio": 0.194,
          "tech_bug_ratio": 0.659,
          "billing_refund_ratio": 0.163,
          "top_product": "SmartHub X2",
          "segment_name": "At-Risk Friction Seekers",
          "recommended_action": "Trigger proactive escalation & SLA fast-track when tickets arrive."
        }
      ]
    }
  },
  "open_ticket_risk_queue": [
    {
      "ticket_id": "TKT-11447",
      "customer_name": "Noah Sharma",
      "product_purchased": "MobileConnect",
      "ticket_type": "Product Bug",
      "ticket_channel": "Email",
      "ticket_priority": "Medium",
      "ticket_status": "Pending",
      "predicted_resolution_hours": 59.47,
      "predicted_csat": 1.93,
      "sla_risk": "High Risk"
    },
    {
      "ticket_id": "TKT-11125",
      "customer_name": "Elijah Allen",
      "product_purchased": "CloudSync Pro",
      "ticket_type": "Product Bug",
      "ticket_channel": "Email",
      "ticket_priority": "Medium",
      "ticket_status": "Pending",
      "predicted_resolution_hours": 50.33,
      "predicted_csat": 2.56,
      "sla_risk": "High Risk"
    },
    {
      "ticket_id": "TKT-10534",
      "customer_name": "Priya Walker",
      "product_purchased": "AnalyticsSuite",
      "ticket_type": "Product Bug",
      "ticket_channel": "Web Portal",
      "ticket_priority": "Medium",
      "ticket_status": "Open",
      "predicted_resolution_hours": 40.79,
      "predicted_csat": 2.85,
      "sla_risk": "High Risk"
    },
    {
      "ticket_id": "TKT-11266",
      "customer_name": "Noah Patel",
      "product_purchased": "DataBridge",
      "ticket_type": "Product Bug",
      "ticket_channel": "Live Chat",
      "ticket_priority": "Low",
      "ticket_status": "Pending",
      "predicted_resolution_hours": 49.53,
      "predicted_csat": 2.89,
      "sla_risk": "High Risk"
    },
    {
      "ticket_id": "TKT-10063",
      "customer_name": "Kavya Taylor",
      "product_purchased": "CloudSync Pro",
      "ticket_type": "Product Bug",
      "ticket_channel": "Email",
      "ticket_priority": "Medium",
      "ticket_status": "Open",
      "predicted_resolution_hours": 42.56,
      "predicted_csat": 2.9,
      "sla_risk": "High Risk"
    },
    {
      "ticket_id": "TKT-10366",
      "customer_name": "Diya Johnson",
      "product_purchased": "DataBridge",
      "ticket_type": "Product Bug",
      "ticket_channel": "Phone",
      "ticket_priority": "Low",
      "ticket_status": "Pending",
      "predicted_resolution_hours": 49.93,
      "predicted_csat": 2.96,
      "sla_risk": "High Risk"
    },
    {
      "ticket_id": "TKT-10282",
      "customer_name": "Chloe Martinez",
      "product_purchased": "SecureVault",
      "ticket_type": "Refund Request",
      "ticket_channel": "Email",
      "ticket_priority": "Low",
      "ticket_status": "Open",
      "predicted_resolution_hours": 29.36,
      "predicted_csat": 2.97,
      "sla_risk": "High Risk"
    },
    {
      "ticket_id": "TKT-10435",
      "customer_name": "Aarav Reddy",
      "product_purchased": "CloudSync Pro",
      "ticket_type": "Product Bug",
      "ticket_channel": "Email",
      "ticket_priority": "Low",
      "ticket_status": "Pending",
      "predicted_resolution_hours": 42.1,
      "predicted_csat": 3.06,
      "sla_risk": "High Risk"
    },
    {
      "ticket_id": "TKT-11286",
      "customer_name": "Benjamin Brown",
      "product_purchased": "CloudSync Pro",
      "ticket_type": "Technical Issue",
      "ticket_channel": "Email",
      "ticket_priority": "Low",
      "ticket_status": "Open",
      "predicted_resolution_hours": 38.26,
      "predicted_csat": 3.12,
      "sla_risk": "High Risk"
    },
    {
      "ticket_id": "TKT-10837",
      "customer_name": "Elijah Moore",
      "product_purchased": "AnalyticsSuite",
      "ticket_type": "Account Access",
      "ticket_channel": "Email",
      "ticket_priority": "Medium",
      "ticket_status": "Pending",
      "predicted_resolution_hours": 24.58,
      "predicted_csat": 3.15,
      "sla_risk": "High Risk"
    },
    {
      "ticket_id": "TKT-11117",
      "customer_name": "Rohan Nair",
      "product_purchased": "MobileConnect",
      "ticket_type": "Technical Issue",
      "ticket_channel": "Email",
      "ticket_priority": "Low",
      "ticket_status": "Pending",
      "predicted_resolution_hours": 35.56,
      "predicted_csat": 3.17,
      "sla_risk": "High Risk"
    },
    {
      "ticket_id": "TKT-10352",
      "customer_name": "Aarav Miller",
      "product_purchased": "DataBridge",
      "ticket_type": "Product Bug",
      "ticket_channel": "Web Portal",
      "ticket_priority": "High",
      "ticket_status": "Open",
      "predicted_resolution_hours": 41.93,
      "predicted_csat": 3.18,
      "sla_risk": "High Risk"
    },
    {
      "ticket_id": "TKT-10535",
      "customer_name": "Kavya Patel",
      "product_purchased": "SmartHub X2",
      "ticket_type": "Refund Request",
      "ticket_channel": "Email",
      "ticket_priority": "Medium",
      "ticket_status": "Open",
      "predicted_resolution_hours": 26.39,
      "predicted_csat": 3.18,
      "sla_risk": "High Risk"
    },
    {
      "ticket_id": "TKT-11418",
      "customer_name": "Maya Thomas",
      "product_purchased": "SecureVault",
      "ticket_type": "Product Bug",
      "ticket_channel": "Live Chat",
      "ticket_priority": "Low",
      "ticket_status": "Open",
      "predicted_resolution_hours": 31.92,
      "predicted_csat": 3.21,
      "sla_risk": "High Risk"
    },
    {
      "ticket_id": "TKT-10941",
      "customer_name": "Oliver Young",
      "product_purchased": "DataBridge",
      "ticket_type": "Refund Request",
      "ticket_channel": "Email",
      "ticket_priority": "High",
      "ticket_status": "Pending",
      "predicted_resolution_hours": 21.59,
      "predicted_csat": 3.21,
      "sla_risk": "Medium Risk"
    },
    {
      "ticket_id": "TKT-10531",
      "customer_name": "Ethan Garcia",
      "product_purchased": "DataBridge",
      "ticket_type": "Product Bug",
      "ticket_channel": "Social Media",
      "ticket_priority": "High",
      "ticket_status": "Open",
      "predicted_resolution_hours": 36.63,
      "predicted_csat": 3.25,
      "sla_risk": "High Risk"
    },
    {
      "ticket_id": "TKT-10002",
      "customer_name": "Maya Mehta",
      "product_purchased": "SmartHub X2",
      "ticket_type": "Product Bug",
      "ticket_channel": "Phone",
      "ticket_priority": "Low",
      "ticket_status": "Open",
      "predicted_resolution_hours": 36.06,
      "predicted_csat": 3.28,
      "sla_risk": "High Risk"
    },
    {
      "ticket_id": "TKT-10611",
      "customer_name": "Chloe Reddy",
      "product_purchased": "SmartHub X2",
      "ticket_type": "Product Bug",
      "ticket_channel": "Phone",
      "ticket_priority": "Medium",
      "ticket_status": "Open",
      "predicted_resolution_hours": 33.32,
      "predicted_csat": 3.34,
      "sla_risk": "High Risk"
    },
    {
      "ticket_id": "TKT-11221",
      "customer_name": "Vikram Walker",
      "product_purchased": "SmartHub X2",
      "ticket_type": "Product Bug",
      "ticket_channel": "Email",
      "ticket_priority": "Medium",
      "ticket_status": "Open",
      "predicted_resolution_hours": 32.93,
      "predicted_csat": 3.34,
      "sla_risk": "High Risk"
    },
    {
      "ticket_id": "TKT-10360",
      "customer_name": "Daniel Young",
      "product_purchased": "CloudSync Pro",
      "ticket_type": "Product Bug",
      "ticket_channel": "Live Chat",
      "ticket_priority": "High",
      "ticket_status": "Open",
      "predicted_resolution_hours": 31.84,
      "predicted_csat": 3.35,
      "sla_risk": "High Risk"
    }
  ],
  "decisions": [
    {
      "category": "SLA & Channel Routing",
      "severity": "High",
      "title": "Reduce First Response Delay on Email",
      "evidence": "Email averages 5.4h first response (3.64 CSAT across 464 tickets).",
      "action": "Shift 20% of triage capacity during peak hours and enable automated acknowledgment templates."
    },
    {
      "category": "Resolution Bottleneck",
      "severity": "High",
      "title": "Create Tier-2 Fast Lane for Product Bug",
      "evidence": "Product Bug tickets average 33.9h to resolve with 3.29 average CSAT.",
      "action": "Auto-attach diagnostic logs at intake and route directly to specialist pods."
    },
    {
      "category": "Customer Retention",
      "severity": "Medium",
      "title": "Proactive Outreach for 'At-Risk Friction Seekers'",
      "evidence": "44 customers (9.4%) average 3.09 CSAT and 34.4h resolution.",
      "action": "Trigger proactive escalation & SLA fast-track when tickets arrive."
    },
    {
      "category": "Product Quality & Queue Triage",
      "severity": "Medium",
      "title": "Inspect DataBridge Ticket Drivers & 64 At-Risk Open Tickets",
      "evidence": "DataBridge has the lowest CSAT (3.77); 64 open/pending tickets currently breach risk thresholds.",
      "action": "Prioritize open tickets flagged 'High Risk' in today's queue and publish top-issue KB guides."
    }
  ]
};
