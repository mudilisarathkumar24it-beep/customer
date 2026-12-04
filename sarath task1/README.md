# Customer Support Ticket Intelligence — Multi-Format Prototypes

This workspace implements your Customer Support Ticket flowchart (`A -> K`) in **three different prototype formats**, all backed by a shared synthetic dataset and `scikit-learn` ML pipeline.

## Architecture Mapping (`A -> K`)
- **A–E (Dataset Schema)**: Generated in [customer_support_tickets.csv](file:///c:/Users/TARUN%20KUMAR/OneDrive/Desktop/sarath%20task1/data/customer_support_tickets.csv) via [generate_data.py](file:///c:/Users/TARUN%20KUMAR/OneDrive/Desktop/sarath%20task1/src/generate_data.py)
- **F (Prepare & Analyze Data)**: Missing value imputation, purchase tenure, text length & urgency scoring in [pipeline.py](file:///c:/Users/TARUN%20KUMAR/OneDrive/Desktop/sarath%20task1/src/pipeline.py)
- **H (`H1`) Predict Customer Satisfaction**: `RandomForestRegressor` predicting 1–5 CSAT rating
- **I (`I1`) Predict Ticket Resolution Time**: `RandomForestRegressor` predicting hours to resolve
- **J (`J1`) Segment Customers**: `KMeans` clustering on ticket patterns & satisfaction
- **K Improve Support Decisions**: Open/pending ticket risk triage & channel/product operational actions

---

## Prototype 1: Standalone Interactive Web Dashboard (HTML/CSS/JS)
- Location: [index.html](file:///c:/Users/TARUN%20KUMAR/OneDrive/Desktop/sarath%20task1/web_prototype/index.html)
- Open `web_prototype/index.html` directly in any browser (no server or build step needed).
- Features:
  1. **Interactive Flowchart Explorer (`A–K`)**: Click any node to inspect fields & live metrics.
  2. **Data & Metrics (`F`)**: CSAT distribution, channel FRT vs CSAT, resolution time by type, product CSAT.
  3. **Live ML Predictor (`H & I`)**: Interactive What-If ticket simulator + trained model benchmarks.
  4. **Customer Segments (`J`)**: Cluster cards + SVG trade-off scatter plot.
  5. **Support Decisions (`K`)**: Executive action cards & filterable open-ticket risk queue.

## Prototype 2: Python + Streamlit ML App
- Location: [app.py](file:///c:/Users/TARUN%20KUMAR/OneDrive/Desktop/sarath%20task1/streamlit_app/app.py)
- Supports uploading your own CSV, adjusting K-Means cluster count `k`, Plotly interactive visualizations, and live `scikit-learn` ticket prediction.
- Run with:
  ```bash
  pip install -r requirements.txt
  streamlit run streamlit_app/app.py
  ```

## Prototype 3: Python ML Pipeline & Jupyter Notebook
- Pipeline CLI: `python -m src.pipeline` (trains models, saves `.joblib` artifacts, refreshes `models/insights_export.json` and `web_prototype/data_bundle.js`).
- Notebook: [customer_support_analysis.ipynb](file:///c:/Users/TARUN%20KUMAR/OneDrive/Desktop/sarath%20task1/notebooks/customer_support_analysis.ipynb)
- Run tests:
  ```bash
  pytest -v
  ```
