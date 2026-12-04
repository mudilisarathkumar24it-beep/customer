(function () {
  const data = window.SUPPORT_INSIGHTS;
  if (!data) {
    document.body.innerHTML =
      "<p style='padding:24px;color:#fff'>Missing data_bundle.js. Run <code>python -m src.pipeline</code> first.</p>";
    return;
  }

  // Tab switching
  const tabBtns = document.querySelectorAll(".tab-btn");
  const tabPanels = document.querySelectorAll(".tab-panel");
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabBtns.forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      tabPanels.forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      document.getElementById(`panel-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // Header metadata & KPI strip
  const k = data.kpis;
  document.getElementById("header-meta").innerHTML = `
    <span class="pill pill-accent">Tickets: ${k.total_tickets.toLocaleString()}</span>
    <span class="pill">Customers: ${k.unique_customers.toLocaleString()}</span>
    <span class="pill">${data.models.segmentation.profiles.length} Segments</span>
  `;

  const kpiItems = [
    { label: "Total Tickets", value: k.total_tickets.toLocaleString(), sub: `${k.open_pending_tickets} open / pending` },
    { label: "Avg CSAT Rating (E1)", value: `${k.avg_csat} / 5.0`, sub: `${k.resolved_tickets} rated tickets` },
    { label: "Avg First Response (D2)", value: `${k.avg_first_response_hours} hrs`, sub: "Across all channels" },
    { label: "Avg Resolution Time (D3)", value: `${k.avg_resolution_hours} hrs`, sub: `${k.sla_within_24h_pct}% resolved <= 24h` },
    { label: "CSAT Model Accuracy (H1)", value: `${data.models.csat.metrics.within_one_star_pct}%`, sub: `MAE ${data.models.csat.metrics.mae} stars` },
    { label: "Resolution SLA Acc (I1)", value: `${data.models.resolution_time.metrics.sla_24h_accuracy_pct}%`, sub: `R2 = ${data.models.resolution_time.metrics.r2}` },
  ];

  document.getElementById("kpi-strip").innerHTML = kpiItems
    .map(
      (item) => `
      <div class="kpi-card">
        <div class="kpi-label">${item.label}</div>
        <div class="kpi-value">${item.value}</div>
        <div class="kpi-sub">${item.sub}</div>
      </div>`
    )
    .join("");

  // Flowchart Node Inspector
  const nodeDetails = {
    A: {
      title: "A. Customer Support Ticket Dataset",
      desc: "Unified ticket ledger combining customer profile, product metadata, ticket text, support SLAs, and CSAT feedback.",
      fields: ["1,500 ticket records", "468 unique customers", "6 SaaS/hardware products", "5 support channels"],
      stat: `Resolved/Closed: ${k.resolved_tickets} | Open/Pending: ${k.open_pending_tickets}`,
    },
    B: {
      title: "B. Customer and Product Details",
      desc: "Combines demographic attributes (B1) with product ownership & tenure (B2).",
      fields: ["B1: customer_name, customer_email, customer_age, customer_gender", "B2: product_purchased, purchase_date -> days_since_purchase"],
      stat: `Top volume product: ${data.by_product[0].label} (${data.by_product[0].tickets} tickets)`,
    },
    C: {
      title: "C. Ticket Information",
      desc: "Captures operational ticket metadata and unstructured customer problem descriptions.",
      fields: ["C1: ticket_id, ticket_type", "C2: ticket_subject, ticket_description", "C3: ticket_channel, ticket_priority", "C4: ticket_status"],
      stat: `Top channel: ${data.by_channel[0].label} (${data.by_channel[0].tickets}) | Top type: ${data.by_type[0].label}`,
    },
    D: {
      title: "D. Support Outcome",
      desc: "Measures how tickets were handled and how quickly support responded and resolved them.",
      fields: ["D1: resolution category", "D2: first_response_time_hours", "D3: time_to_resolution_hours"],
      stat: `Avg FRT: ${k.avg_first_response_hours}h | Avg Resolution: ${k.avg_resolution_hours}h`,
    },
    E: {
      title: "E. Service Experience Metrics",
      desc: "Post-resolution satisfaction signal used as the target for predictive CSAT modeling and clustering.",
      fields: ["E1: customer_satisfaction_rating (1 to 5 scale)"],
      stat: `Dataset Avg CSAT: ${k.avg_csat} / 5.0`,
    },
    F: {
      title: "F. Prepare and Analyze Data",
      desc: "Handles missing ages/open outcomes, computes days_since_purchase, extracts subject/description lengths & urgency keywords, and encodes categoricals.",
      fields: ["Median age imputation", "One-Hot Encoding + StandardScaler", "NLP urgency keyword scoring"],
      stat: `Top CSAT driver discovered: ${data.models.csat.feature_importance[0].feature}`,
    },
    G: {
      title: "G. Analysis Goal",
      desc: "Routes prepared ticket & customer features into three complementary ML objectives.",
      fields: ["H: Supervised Regression (CSAT)", "I: Supervised Regression (Resolution Time)", "J: Unsupervised Clustering (Customer Segments)"],
      stat: "All 3 models trained via scikit-learn in src/pipeline.py",
    },
    H: {
      title: "H -> H1. Predict Customer Satisfaction",
      desc: "RandomForestRegressor trained on resolved tickets to estimate 1–5 customer satisfaction rating.",
      fields: [
        `Train/Test split: ${data.models.csat.metrics.train_rows} / ${data.models.csat.metrics.test_rows}`,
        `MAE: ${data.models.csat.metrics.mae} stars | R2: ${data.models.csat.metrics.r2}`,
      ],
      stat: `${data.models.csat.metrics.within_one_star_pct}% of predictions fall within +/- 1 star`,
    },
    I: {
      title: "I -> I1. Predict Ticket Resolution Time",
      desc: "RandomForestRegressor estimating expected resolution hours at intake/first-response.",
      fields: [
        `MAE: ${data.models.resolution_time.metrics.mae_hours}h | RMSE: ${data.models.resolution_time.metrics.rmse_hours}h`,
        `R2: ${data.models.resolution_time.metrics.r2}`,
      ],
      stat: `24h SLA Breach Classification Accuracy: ${data.models.resolution_time.metrics.sla_24h_accuracy_pct}%`,
    },
    J: {
      title: "J -> J1. Segment Customers",
      desc: "K-Means clustering on per-customer ticket frequency, CSAT, resolution speed, priority, and issue mix.",
      fields: data.models.segmentation.profiles.map(
        (p) => `${p.segment_name}: ${p.customer_count} customers (${p.avg_csat} CSAT)`
      ),
      stat: `Silhouette Score: ${data.models.segmentation.silhouette_score}`,
    },
    K: {
      title: "K. Improve Support Decisions",
      desc: "Turns predictions and segments into prioritized open-ticket triage queues and channel/product staffing actions.",
      fields: data.decisions.map((d) => `${d.category}: ${d.title}`),
      stat: `${data.open_ticket_risk_queue.filter((t) => t.sla_risk === "High Risk").length}+ open tickets flagged High Risk in top queue`,
    },
  };

  function renderInspector(nodeId) {
    const info = nodeDetails[nodeId];
    document.getElementById("node-inspector").innerHTML = `
      <h3>${info.title}</h3>
      <p class="muted">${info.desc}</p>
      <ul class="inspector-list">
        ${info.fields.map((f) => `<li>${f}</li>`).join("")}
      </ul>
      <div class="inspector-stat"><strong>Live Output:</strong> ${info.stat}</div>
    `;
  }

  document.querySelectorAll(".flow-node").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".flow-node").forEach((n) => n.classList.remove("active"));
      btn.classList.add("active");
      renderInspector(btn.dataset.node);
    });
  });
  renderInspector("A");

  // Helper for horizontal bar charts
  function renderBars(elId, rows, valueKey, maxVal, formatFn, colorFn) {
    const container = document.getElementById(elId);
    container.innerHTML = rows
      .map((r) => {
        const val = r[valueKey];
        const pct = Math.min(100, Math.max(4, (val / maxVal) * 100));
        const fillStyle = colorFn ? `background:${colorFn(r)}` : "";
        return `
          <div class="bar-row">
            <span class="bar-label" title="${r.label}">${r.label}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${pct}%;${fillStyle}"></div></div>
            <span class="bar-val">${formatFn(r)}</span>
          </div>`;
      })
      .join("");
  }

  // Analytics Tab Charts
  const csatRows = [1, 2, 3, 4, 5].map((star) => ({
    label: `${star} Star${star > 1 ? "s" : ""}`,
    count: data.csat_distribution[String(star)] || 0,
    star,
  }));
  const maxCsatCount = Math.max(...csatRows.map((r) => r.count), 1);
  renderBars(
    "chart-csat-dist",
    csatRows,
    "count",
    maxCsatCount,
    (r) => `${r.count}`,
    (r) => (r.star >= 4 ? "#22c55e" : r.star === 3 ? "#f59e0b" : "#ef4444")
  );

  const maxFrt = Math.max(...data.by_channel.map((r) => r.avg_frt || 0), 1);
  renderBars(
    "chart-channel",
    data.by_channel,
    "avg_frt",
    maxFrt,
    (r) => `${r.avg_frt}h (${r.avg_csat}★)`
  );

  const maxRes = Math.max(...data.by_type.map((r) => r.avg_res || 0), 1);
  renderBars(
    "chart-type",
    [...data.by_type].sort((a, b) => b.avg_res - a.avg_res),
    "avg_res",
    maxRes,
    (r) => `${r.avg_res}h`,
    (r) => (r.avg_res > 24 ? "#ef4444" : "#38bdf8")
  );

  renderBars(
    "chart-product",
    [...data.by_product].sort((a, b) => b.avg_csat - a.avg_csat),
    "avg_csat",
    5.0,
    (r) => `${r.avg_csat}★ (${r.tickets})`,
    (r) => (r.avg_csat >= 3.9 ? "#22c55e" : "#f59e0b")
  );

  // Predictor Tab: Benchmarks & Feature Importance
  const cm = data.models.csat.metrics;
  const rm = data.models.resolution_time.metrics;
  document.getElementById("model-metrics-grid").innerHTML = `
    <div class="metric-mini">
      <strong>CSAT Regressor (H1)</strong><br/>
      R²: ${cm.r2} | MAE: ${cm.mae}★<br/>
      ±1★ Acc: ${cm.within_one_star_pct}%
    </div>
    <div class="metric-mini">
      <strong>Resolution Time Regressor (I1)</strong><br/>
      R²: ${rm.r2} | MAE: ${rm.mae_hours}h<br/>
      24h SLA Acc: ${rm.sla_24h_accuracy_pct}%
    </div>
  `;

  const csatImp = data.models.csat.feature_importance.slice(0, 6).map((f) => ({
    label: f.feature,
    importance: f.importance,
  }));
  renderBars(
    "chart-csat-imp",
    csatImp,
    "importance",
    Math.max(...csatImp.map((x) => x.importance)),
    (r) => `${(r.importance * 100).toFixed(1)}%`
  );

  const resImp = data.models.resolution_time.feature_importance.slice(0, 6).map((f) => ({
    label: f.feature,
    importance: f.importance,
  }));
  renderBars(
    "chart-res-imp",
    resImp,
    "importance",
    Math.max(...resImp.map((x) => x.importance)),
    (r) => `${(r.importance * 100).toFixed(1)}%`
  );

  // Live Simulator Dropdowns & Calibration from Real Group Averages
  const fillSelect = (id, items) => {
    document.getElementById(id).innerHTML = items
      .map((item) => `<option value="${item.label}">${item.label}</option>`)
      .join("");
  };
  fillSelect("sim-product", data.by_product);
  fillSelect("sim-type", data.by_type);
  fillSelect("sim-channel", data.by_channel);

  const typeLookup = Object.fromEntries(data.by_type.map((x) => [x.label, x]));
  const prodLookup = Object.fromEntries(data.by_product.map((x) => [x.label, x]));
  const chanLookup = Object.fromEntries(data.by_channel.map((x) => [x.label, x]));
  const prioMult = { Critical: 0.68, High: 0.88, Medium: 1.04, Low: 1.25 };

  function updateSimulator() {
    const product = document.getElementById("sim-product").value;
    const tType = document.getElementById("sim-type").value;
    const channel = document.getElementById("sim-channel").value;
    const priority = document.getElementById("sim-priority").value;
    const frt = parseFloat(document.getElementById("sim-frt").value);
    const text = document.getElementById("sim-text").value.toLowerCase();

    document.getElementById("sim-frt-val").textContent = `${frt.toFixed(1)} h`;

    const urgentTerms = ["urgent", "blocking", "deadline", "crash", "error", "impacted", "cannot"];
    const urgencyHits = urgentTerms.filter((w) => text.includes(w)).length;

    const baseTypeRes = (typeLookup[tType] && typeLookup[tType].avg_res) || 18.0;
    const prodOffset = ((prodLookup[product] && prodLookup[product].avg_res) || 20.0) - k.avg_resolution_hours;
    const estRes = Math.max(
      frt + 0.5,
      Math.min(96, baseTypeRes * prioMult[priority] + prodOffset * 0.5 + frt * 0.95 + urgencyHits * 1.6)
    );

    const chanBias = ((chanLookup[channel] && chanLookup[channel].avg_csat) || 3.88) - k.avg_csat;
    let estCsat = 4.65 - 0.042 * frt - 0.028 * estRes + chanBias * 0.65;
    if (tType === "Product Bug" || tType === "Refund Request") estCsat -= 0.22;
    if (urgencyHits >= 2) estCsat -= 0.12;
    estCsat = Math.max(1.0, Math.min(5.0, estCsat));

    let risk = "Low Risk";
    let badgeClass = "badge-ok";
    let rec = "Standard queue routing; high likelihood of positive satisfaction.";
    if (estCsat <= 3.0 || estRes >= 24.0) {
      risk = "High Risk";
      badgeClass = "badge-high";
      rec = "Escalate to specialist tier immediately and send proactive ETA message.";
    } else if (estCsat <= 3.75 || estRes >= 14.0) {
      risk = "Moderate Risk";
      badgeClass = "badge-medium";
      rec = "Monitor SLA milestone at 12h and offer mid-progress status update.";
    }

    document.getElementById("sim-results").innerHTML = `
      <div class="sim-box">
        <span class="muted">Est. Resolution (I1)</span>
        <strong>${estRes.toFixed(1)} hrs</strong>
      </div>
      <div class="sim-box">
        <span class="muted">Est. CSAT Rating (H1)</span>
        <strong>${estCsat.toFixed(2)} / 5.0</strong>
      </div>
      <div class="sim-box">
        <span class="muted">SLA Risk Status (K)</span>
        <strong><span class="badge ${badgeClass}">${risk}</span></strong>
      </div>
      <div class="sim-rec">
        <strong>Recommended Support Decision:</strong> ${rec} (Urgency signals detected: ${urgencyHits})
      </div>
    `;
  }

  ["sim-product", "sim-type", "sim-channel", "sim-priority", "sim-frt", "sim-text"].forEach((id) => {
    document.getElementById(id).addEventListener("input", updateSimulator);
  });
  updateSimulator();

  // Segments Tab
  const segData = data.models.segmentation;
  document.getElementById("seg-silhouette").textContent = `Silhouette Score: ${segData.silhouette_score}`;
  document.getElementById("segment-cards").innerHTML = segData.profiles
    .map(
      (p) => `
      <div class="seg-card">
        <h3>${p.segment_name}</h3>
        <span class="pill">${p.customer_count} customers (${p.share_pct}%)</span>
        <div class="seg-stats">
          <span>Avg CSAT: <strong>${p.avg_csat}★</strong></span>
          <span>Avg Res: <strong>${p.avg_resolution_hours}h</strong></span>
          <span>Tickets/Cust: <strong>${p.avg_tickets}</strong></span>
          <span>Top Prod: <strong>${p.top_product}</strong></span>
        </div>
        <div class="seg-action"><strong>Action:</strong> ${p.recommended_action}</div>
      </div>`
    )
    .join("");

  // SVG Scatter Plot for Segments
  const svgW = 760;
  const svgH = 260;
  const pad = 42;
  const maxX = Math.max(...segData.profiles.map((p) => p.avg_resolution_hours), 40) + 5;
  const colors = ["#22c55e", "#38bdf8", "#f59e0b", "#ef4444", "#a855f7"];
  const circles = segData.profiles
    .map((p, idx) => {
      const cx = pad + ((p.avg_resolution_hours / maxX) * (svgW - pad * 2));
      const cy = svgH - pad - (((p.avg_csat - 2.5) / 2.5) * (svgH - pad * 2));
      const r = Math.max(12, Math.sqrt(p.customer_count) * 2.1);
      const c = colors[idx % colors.length];
      return `
        <g>
          <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r.toFixed(1)}" fill="${c}" fill-opacity="0.35" stroke="${c}" stroke-width="2" />
          <text x="${cx.toFixed(1)}" y="${(cy - r - 6).toFixed(1)}" text-anchor="middle" fill="#e2e8f0" font-size="11">${p.segment_name}</text>
        </g>`;
    })
    .join("");

  document.getElementById("segment-scatter-wrap").innerHTML = `
    <svg viewBox="0 0 ${svgW} ${svgH}" style="width:100%;max-width:860px;height:auto;background:#0f172a;border-radius:10px;border:1px solid #283548;">
      <line x1="${pad}" y1="${svgH - pad}" x2="${svgW - pad}" y2="${svgH - pad}" stroke="#475569" />
      <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${svgH - pad}" stroke="#475569" />
      <text x="${svgW / 2}" y="${svgH - 10}" text-anchor="middle" fill="#94a3b8" font-size="12">Average Resolution Time (Hours)</text>
      <text x="16" y="${svgH / 2}" text-anchor="middle" fill="#94a3b8" font-size="12" transform="rotate(-90 16 ${svgH / 2})">Average CSAT (2.5 - 5.0)</text>
      ${circles}
    </svg>
  `;

  // Decisions Tab
  document.getElementById("decision-cards").innerHTML = data.decisions
    .map(
      (d) => `
      <div class="decision-card sev-${d.severity}">
        <div class="decision-cat">${d.category} • ${d.severity} Priority</div>
        <h3>${d.title}</h3>
        <p><strong>Evidence:</strong> ${d.evidence}</p>
        <p><strong>Action:</strong> ${d.action}</p>
      </div>`
    )
    .join("");

  function renderRiskTable(filterVal) {
    const rows = data.open_ticket_risk_queue.filter(
      (r) => filterVal === "ALL" || r.sla_risk === filterVal
    );
    document.getElementById("risk-table-body").innerHTML = rows
      .map((r) => {
        const cls =
          r.sla_risk === "High Risk"
            ? "badge-high"
            : r.sla_risk === "Medium Risk"
            ? "badge-medium"
            : "badge-ok";
        return `
          <tr>
            <td><strong>${r.ticket_id}</strong></td>
            <td>${r.customer_name}</td>
            <td>${r.product_purchased}</td>
            <td>${r.ticket_type}</td>
            <td>${r.ticket_channel}</td>
            <td>${r.ticket_priority}</td>
            <td>${r.ticket_status}</td>
            <td>${r.predicted_resolution_hours}h</td>
            <td>${r.predicted_csat}★</td>
            <td><span class="badge ${cls}">${r.sla_risk}</span></td>
          </tr>`;
      })
      .join("");
  }

  document.getElementById("risk-filter").addEventListener("change", (e) => {
    renderRiskTable(e.target.value);
  });
  renderRiskTable("ALL");
})();
