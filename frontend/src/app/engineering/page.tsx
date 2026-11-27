"use client";

import { useEffect, useState } from "react";
import { api, type Overview, type EvaluationReport, type EvaluationMetrics, type OfflineCFReport } from "@/lib/api";

const DISPLAY_METHODS: { key: string; name: string; note: string }[] = [
  { key: "popularity", name: "Popularity baseline", note: "Historical completions before cutoff" },
  { key: "content_only", name: "TF-IDF content-only", note: "Goal-to-course relevance" },
  { key: "content_plus_skill_gap", name: "Content + skill-gap", note: "Current API's fixed-weight recommendation method" },
];
const fmt = (x: number | null | undefined) => x == null ? "—" : `${(100 * x).toFixed(1)}%`;
const ms = (x: number | null | undefined) => x == null ? "—" : `${x.toFixed(1)} ms`;

function MetricsSummary({ metrics, k }: { metrics: EvaluationMetrics; k: number }) {
  const values = [
    { title: `Precision@${k}`, value: fmt(metrics.precision_at_k), detail: "Mean relevant items among Top-K" },
    { title: `Recall@${k}`, value: fmt(metrics.recall_at_k), detail: "Mean recovery of eligible holdouts" },
    { title: `NDCG@${k}`, value: fmt(metrics.ndcg_at_k), detail: "Position-sensitive relevance" },
    { title: "Catalog coverage", value: fmt(metrics.catalog_coverage), detail: "Across eligible catalog" },
    { title: "Intra-list diversity", value: fmt(metrics.intra_list_diversity), detail: "Mean TF-IDF dissimilarity" },
    { title: "P95 ranking latency", value: ms(metrics.p95_latency_ms), detail: "In-process only, not API latency" },
  ];
  return <div className="evaluation-grid eval-live-grid">{values.map((m) =>
    <div key={m.title} className="metric-empty metric-measured"><span>{m.title}</span><strong>{m.value}</strong><small>{m.detail}</small></div>
  )}</div>;
}

export default function AdminPage() {
  const [overview, setOverview] = useState<Overview | null>(null);
  const [report, setReport] = useState<EvaluationReport | null>(null);
  const [cfReport, setCfReport] = useState<OfflineCFReport | null>(null);
  const [period, setPeriod] = useState<"validation" | "test">("test");
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([api.overview(), api.evaluation(), api.offlineCF()])
      .then(([stats, evaluation, research]) => { setOverview(stats); setReport(evaluation); setCfReport(research); })
      .catch((e: Error) => setError(e.message));
  }, []);
  const total = overview ? Object.values(overview.difficulty_counts).reduce((a, b) => a + b, 0) : 1;
  const window = report?.windows?.[period];
  const current = window?.methods.content_plus_skill_gap;
  const k = report?.k || 5;

  return (
    <div className="page">
      <header className="topbar"><div className="breadcrumbs">Workspace <span>/</span> <strong>Admin analytics</strong></div><div className="topbar-right"><span className="status-dot"/> Local portfolio demo <div className="topbar-avatar">ST</div></div></header>
      <div className="eyebrow">MODEL AND CATALOG OBSERVABILITY</div>
      <h1>Learning <em>insights.</em></h1>
      <p className="intro-desc">Catalog analytics and a reproducible offline recommendation benchmark — research provenance is always shown.</p>
      {error && <div className="error-notice">{error}</div>}
      {!overview && !error && <div className="loading-panel">Loading administrator analytics…</div>}
      {overview && <>
        <div className="stat-grid admin-stats">
          <div className="stat-card"><span className="stat-icon lavender">◎</span><span className="stat-label">Demo learners</span><strong>{overview.learners}</strong><span className="stat-foot">Synthetic profiles only</span></div>
          <div className="stat-card"><span className="stat-icon peach">▦</span><span className="stat-label">Catalog courses</span><strong>{overview.courses}</strong><span className="stat-foot">Eligible &amp; gated catalog</span></div>
          <div className="stat-card"><span className="stat-icon mint">↗</span><span className="stat-label">Recorded interactions</span><strong>{overview.events}</strong><span className="stat-foot">Local demo events only (not benchmark events)</span></div>
        </div>
        <div className="admin-grid">
          <section className="panel"><div className="panel-header"><h3>Catalog by difficulty</h3><span className="subtle-pill">LIVE DATABASE</span></div><p className="panel-sub">Current catalog distribution, independent from the offline benchmark.</p>
            {Object.entries(overview.difficulty_counts).sort().map(([key, amount]) => <div className="admin-bars" key={key}><div className="skill-row-top"><span className="capitalize">{key}</span><strong>{amount} courses</strong></div><div className="skill-track tall"><div className="skill-fill" style={{ width: `${amount / Math.max(total, 1) * 100}%` }}/></div></div>)}
          </section>
          <section className="panel"><div className="panel-header"><h3>Recommendation models</h3><span className="subtle-pill">MODEL TRANSPARENCY</span></div>
            {overview.models.map((m) => <div className="model-row" key={m.version}><div className="model-icon">◈</div><div><strong>{m.name}</strong><p>{m.version} · {m.status}</p></div></div>)}
            <p className="disclaimer">No collaborative model serves the 19-course demo catalog. The active ranking weights are fixed, not learned. Any offline collaborative-filtering research below uses separate course IDs and does not change live recommendations.</p>
          </section>
        </div>
        <section className="panel eval-panel">
          <div className="panel-header eval-header"><div><h3>Offline recommendation evaluation</h3><p className="panel-sub">Chronological replay with a separate, clearly labeled evaluation dataset.</p></div><span className="pending-tag">SYNTHETIC FIXTURE ONLY</span></div>
          {report?.windows && window && current ? <>
            <div className="eval-banner"><strong>Diagnostic benchmark — NOT real learner outcomes</strong><p>{report.headline_warning}</p></div>
            <div className="eval-controls"><div className="eval-tabs" role="group" aria-label="Select evaluation period">
              <button className={period === "validation" ? "selected" : ""} type="button" onClick={() => setPeriod("validation")}>Validation</button>
              <button className={period === "test" ? "selected" : ""} type="button" onClick={() => setPeriod("test")}>Test</button>
            </div><span className="eval-caption">{window.evaluated_learners} evaluable synthetic learners · {report.input_counts?.events} timestamped fixture events</span></div>
            <MetricsSummary metrics={current} k={k}/>
            <div className="comparison-heading"><h3>Baseline comparison</h3><p>Same chronological window and evaluation labels · no test-set tuning</p></div>
            <div className="eval-table-scroll"><table className="eval-table"><thead><tr><th>Method</th><th>Precision@{k}</th><th>Recall@{k}</th><th>NDCG@{k}</th><th>Coverage</th><th>Candidate recall</th><th>P95 rank</th></tr></thead>
              <tbody>{DISPLAY_METHODS.map(({key, name, note}) => { const m = window.methods[key]; return m ? <tr key={key} className={key === "content_plus_skill_gap" ? "eval-active-row" : ""}><td><strong>{name}</strong><small>{note}</small></td><td>{fmt(m.precision_at_k)}</td><td>{fmt(m.recall_at_k)}</td><td>{fmt(m.ndcg_at_k)}</td><td>{fmt(m.catalog_coverage)}</td><td>{fmt(m.candidate_recall)}</td><td>{ms(m.p95_latency_ms)}</td></tr> : null; })}</tbody>
            </table></div>
            <div className="eval-method-note"><div><strong>Cold-start diagnostic</strong><p>{current.cold_start.users} synthetic learners had no past course completions at the cutoff. Recall@{k}: {fmt(current.cold_start.recall_at_k)}; NDCG@{k}: {fmt(current.cold_start.ndcg_at_k)}.</p></div>
              <div><strong>Prerequisite safety</strong><p>{window.excluded_future_positives_not_eligible_at_cutoff} future completions excluded from relevance labels because their prerequisites were not satisfied at prediction time.</p></div></div>
            <p className="disclaimer">Evaluation starts after {window.window_start_exclusive.slice(0, 10)} and ends {window.window_end_inclusive.slice(0, 10)}. Scores are synthetic harness diagnostics, not evidence of accuracy on real learners or improvement in educational outcomes. Ranking latency excludes network, database, and cold startup.</p>
          </> : <>
            <div className="loading-panel">{report?.reason || "Run the offline evaluation: cd backend && python -m evaluation.run"}</div>
            <p className="disclaimer">Until a current report exists, quality metrics remain unmeasured.</p>
          </>}
        </section>
        <section className="panel eval-panel">
          <div className="panel-header eval-header"><div><h3>Collaborative filtering research</h3><p className="panel-sub">Separate historical enrollment dataset; research only, not used by the learner dashboard.</p></div><span className="pending-tag">OFFLINE MODEL</span></div>
          {cfReport?.status === "offline_cf_research_only" && cfReport.windows ? <>
            <div className="eval-banner"><strong>{cfReport.source === "synthetic_fixture" ? "Artificial smoke test — NOT real learning outcomes" : "Operator-declared public enrollment data — NOT learning outcomes"}</strong><p>{cfReport.source_description}. This experiment predicts future course enrollments, not learning success. Public dataset IDs do not match our synthetic catalog.</p></div>
            <p className="panel-sub">Training history: {cfReport.training_users} learners · {cfReport.training_events} enrollments · {cfReport.training_catalog_size} course IDs · cutoff {cfReport.model_cutoff?.slice(0,10)}</p>
            <p className="panel-sub">Model version: <strong>{cfReport.model_version ?? "Legacy experiment (rerun training for a version ID)"}</strong> · source fingerprints and artifact SHA-256 saved locally.</p>
            {cfReport.serving_compatibility && <div className="eval-banner"><strong>Serving compatibility check</strong><p>{cfReport.serving_compatibility.shared_course_ids} shared course IDs out of {cfReport.serving_compatibility.demo_catalog_courses} SkillTrellis demo courses. This item-CF model is NOT serving learner recommendations, and course ID overlap alone would never satisfy prerequisites or model-promotion requirements.</p></div>}

            <div className="eval-table-scroll"><table className="eval-table"><thead><tr><th>Window / method</th><th>Users</th><th>Precision@{cfReport.hyperparameters?.k ?? 5}</th><th>Recall@{cfReport.hyperparameters?.k ?? 5}</th><th>NDCG@{cfReport.hyperparameters?.k ?? 5}</th><th>Coverage</th><th>P95 rank</th></tr></thead>
              <tbody>{(["validation", "test"] as const).flatMap(win => ["popularity", "item_cf"].map(method => { const m = cfReport.windows?.[win]?.methods?.[method]; return m ? <tr key={`${win}-${method}`} className={method === "item_cf" ? "eval-active-row" : ""}><td><strong>{win} · {method === "item_cf" ? "Item-item CF" : "Popularity"}</strong></td><td>{m.evaluable_users}</td><td>{fmt(m.precision_at_k)}</td><td>{fmt(m.recall_at_k)}</td><td>{fmt(m.ndcg_at_k)}</td><td>{fmt(m.catalog_coverage)}</td><td>{ms(m.p95_latency_ms)}</td></tr> : null; }))}</tbody>
            </table></div>
            <div className="eval-method-note">{(["validation", "test"] as const).map(periodName => {
              const w = cfReport.windows?.[periodName];
              const audit = w?.catalog_eligibility;
              const itemCF = w?.methods?.item_cf;
              return <div key={periodName}><strong>{periodName === "validation" ? "Validation" : "Test"} · cold-start and denominator audit</strong>
                {audit ? <p>{audit.positive_events_new_to_training_catalog.toLocaleString()} new-course first-enrollment positives excluded ({fmt(audit.new_item_positive_fraction)} of all first-enrollment positives); {audit.users_with_only_new_item_positives.toLocaleString()} learners with only new-course positives omitted. {audit.users_evaluable_on_training_catalog.toLocaleString()} learners evaluated on known courses. <strong>New-course performance: not measured.</strong></p>
                : <p>{w?.excluded_unknown_catalog_positives ?? 0} new-item positives excluded. Re-run training for expanded coverage diagnostics.</p>}
                <p>Cold learner fallback: {itemCF?.cold_users ?? 0} evaluable learners; Recall@{cfReport.hyperparameters?.k ?? 5}: {fmt(itemCF?.cold_user_recall_at_k)}; NDCG@{cfReport.hyperparameters?.k ?? 5}: {fmt(itemCF?.cold_user_ndcg_at_k)}.</p>
              </div>;
            })}</div>
            <p className="disclaimer">Headline NDCG and Recall are conditional on future positives belonging to the training catalog. New courses require a content-based fallback and separate evaluation once metadata is available. No known candidate was treated as an observed rejection. Ranking metrics predict enrollment, not learning success; no live learner is using this model.</p>
          </> : <div className="loading-panel">{cfReport?.reason || "No offline CF report. See docs/DATA.md to train and evaluate."}</div>}
        </section>
        <div className="disclosure"><strong>Research integrity</strong><p>The dashboard’s learner/activity totals come from the mutable local demo database. The evaluation report is computed from a separate synthetic fixture, not those totals. Replacing fixtures with verified, licensed, timestamped learner histories is required before claiming credible offline quality. The original public EdTech job advertiser is not a client.</p></div>
      </>}
      <footer className="page-footer">SKILLTRELLIS LEARNING · Independent portfolio ML project</footer>
    </div>
  );
}
