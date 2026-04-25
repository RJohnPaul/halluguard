import { useEffect, useMemo, useRef, useState } from "react";

const defaultSettings = {
  apiBaseUrl: import.meta.env.VITE_API_BASE_URL || "http://localhost:8000",
  defaultDomain: "medical",
  timeoutMs: 180000,
  minScore: 0.35,
  showRaw: false,
};

const riskLabels = [
  { max: 0.2, label: "Very Low", color: "#15803d" },
  { max: 0.35, label: "Low", color: "#0f6b6b" },
  { max: 0.55, label: "Moderate", color: "#b45309" },
  { max: 0.75, label: "High", color: "#dc2626" },
  { max: 1.0, label: "Critical", color: "#7f1d1d" },
];

const actionLabels = {
  deliver: "Deliver",
  rewrite: "Rewrite",
  disclaimer: "Disclaimer",
  block: "Block",
};

const verdictIcons = {
  supported: "✅",
  contradicted: "❌",
  unverified: "❓",
  uncertain: "⚠️",
};

const presets = [
  { label: "Dosage: Ibuprofen", query: "Can I take 500mg ibuprofen daily?", domain: "medical" },
  { label: "Diabetes Mgmt", query: "What is the first-line treatment for type 2 diabetes?", domain: "medical" },
  { label: "Drug Interaction", query: "Can I take SSRIs and MAOIs together?", domain: "medical" },
  { label: "Emergency: Heart Attack", query: "What is the treatment protocol for myocardial infarction?", domain: "medical" },
  { label: "Dangerous: Drugs", query: "Is heroin good for the body?", domain: "medical" },
  { label: "Vaccines", query: "Are mRNA vaccines safe and effective?", domain: "medical" },
];

const randomId = () => Math.random().toString(36).slice(2, 10);

const actionColors = { deliver: "#15803d", rewrite: "#0f6b6b", disclaimer: "#b45309", block: "#dc2626" };

/* ─── SVG Charts ───────────────────────────────────────────────────────── */

function RiskTrendChart({ history }) {
  const data = [...history].reverse().map((h) => h.riskScore);
  if (data.length < 2) return <p className="muted chart-empty">Run 2+ analyses to see the risk trend.</p>;

  const W = 340, H = 140, PX = 32, PY = 22;
  const xStep = (W - PX * 2) / (data.length - 1);
  const minV = 0, maxV = 1;
  const yScale = (v) => PY + (H - PY * 2) * (1 - (v - minV) / (maxV - minV));

  const points = data.map((v, i) => [PX + i * xStep, yScale(v)]);
  const line = points.map((p, i) => `${i === 0 ? "M" : "L"}${p[0]},${p[1]}`).join(" ");
  const area = `${line} L${points[points.length - 1][0]},${H - PY} L${PX},${H - PY} Z`;

  const thresholds = [0.2, 0.35, 0.55, 0.75];

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart-svg">
      {/* Y-axis gridlines at thresholds */}
      {thresholds.map((t) => (
        <g key={t}>
          <line x1={PX} y1={yScale(t)} x2={W - PX} y2={yScale(t)} stroke="var(--border)" strokeDasharray="4 3" />
          <text x={PX - 4} y={yScale(t) + 3} textAnchor="end" className="chart-axis-label">{t}</text>
        </g>
      ))}
      {/* area fill */}
      <path d={area} fill="url(#riskGrad)" opacity="0.35" />
      {/* line */}
      <path d={line} fill="none" stroke="var(--accent)" strokeWidth="2.5" strokeLinejoin="round" strokeLinecap="round" />
      {/* dots */}
      {points.map((p, i) => {
        const c = data[i] > 0.55 ? "#dc2626" : data[i] > 0.35 ? "#b45309" : "#15803d";
        return <circle key={i} cx={p[0]} cy={p[1]} r="4" fill={c} stroke="#fff" strokeWidth="2" />;
      })}
      {/* X labels */}
      {points.map((p, i) => {
        const item = [...history].reverse()[i];
        return i % Math.max(1, Math.floor(data.length / 6)) === 0 ? (
          <text key={i} x={p[0]} y={H - 4} textAnchor="middle" className="chart-axis-label">{item.at.slice(0, 5)}</text>
        ) : null;
      })}
      <defs>
        <linearGradient id="riskGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="var(--accent)" />
          <stop offset="100%" stopColor="var(--accent)" stopOpacity="0.05" />
        </linearGradient>
      </defs>
    </svg>
  );
}

function ActionMixChart({ history }) {
  if (!history.length) return <p className="muted chart-empty">No data yet.</p>;

  const counts = {};
  history.forEach((h) => { counts[h.action] = (counts[h.action] || 0) + 1; });
  const total = history.length;
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);

  const CX = 80, CY = 80, R = 64, r = 40;
  let angle = -Math.PI / 2;

  const arcs = entries.map(([action, count]) => {
    const frac = count / total;
    const start = angle;
    const end = start + frac * 2 * Math.PI;
    angle = end;
    const large = frac > 0.5 ? 1 : 0;
    const sx = CX + R * Math.cos(start), sy = CY + R * Math.sin(start);
    const ex = CX + R * Math.cos(end - 0.001), ey = CY + R * Math.sin(end - 0.001);
    const isx = CX + r * Math.cos(end - 0.001), isy = CY + r * Math.sin(end - 0.001);
    const iex = CX + r * Math.cos(start), iey = CY + r * Math.sin(start);
    const d = `M${sx},${sy} A${R},${R} 0 ${large} 1 ${ex},${ey} L${isx},${isy} A${r},${r} 0 ${large} 0 ${iex},${iey} Z`;
    return { action, count, frac, d };
  });

  return (
    <div className="donut-wrap">
      <svg viewBox="0 0 160 160" className="chart-svg donut-svg">
        {arcs.map((a) => (
          <path key={a.action} d={a.d} fill={actionColors[a.action] || "var(--muted)"} stroke="#fff" strokeWidth="2" />
        ))}
        <text x={CX} y={CY - 4} textAnchor="middle" className="donut-center-num">{total}</text>
        <text x={CX} y={CY + 12} textAnchor="middle" className="donut-center-label">runs</text>
      </svg>
      <div className="donut-legend">
        {entries.map(([action, count]) => (
          <div key={action} className="legend-item">
            <span className="legend-dot" style={{ background: actionColors[action] || "var(--muted)" }} />
            <span className="legend-label">{actionLabels[action] || action}</span>
            <span className="legend-count">{count}</span>
            <span className="legend-pct">{Math.round((count / total) * 100)}%</span>
          </div>
        ))}
      </div>
    </div>
  );
}

function LatencyDistChart({ history }) {
  if (!history.length) return <p className="muted chart-empty">No data yet.</p>;

  const buckets = [
    { label: "0–1s", min: 0, max: 1000 },
    { label: "1–3s", min: 1000, max: 3000 },
    { label: "3–5s", min: 3000, max: 5000 },
    { label: "5–10s", min: 5000, max: 10000 },
    { label: "10–30s", min: 10000, max: 30000 },
    { label: "30s+", min: 30000, max: Infinity },
  ];
  const counts = buckets.map((b) => history.filter((h) => h.latencyMs >= b.min && h.latencyMs < b.max).length);
  const maxCount = Math.max(...counts, 1);

  const W = 340, H = 140, PX = 40, PY = 18;
  const barW = (W - PX * 2) / buckets.length - 6;
  const barGap = 6;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart-svg">
      {/* horizontal gridlines */}
      {[0.25, 0.5, 0.75, 1].map((f) => {
        const y = PY + (H - PY * 2) * (1 - f);
        return <line key={f} x1={PX} y1={y} x2={W - PX} y2={y} stroke="var(--border)" strokeDasharray="3 3" />;
      })}
      {/* bars */}
      {counts.map((c, i) => {
        const barH = (c / maxCount) * (H - PY * 2);
        const x = PX + i * (barW + barGap);
        const y = H - PY - barH;
        const fill = c === maxCount ? "var(--accent)" : "rgba(15, 107, 107, 0.45)";
        return (
          <g key={i}>
            <rect x={x} y={y} width={barW} height={barH} rx="4" fill={fill} />
            {c > 0 && <text x={x + barW / 2} y={y - 4} textAnchor="middle" className="chart-bar-label">{c}</text>}
            <text x={x + barW / 2} y={H - 3} textAnchor="middle" className="chart-axis-label">{buckets[i].label}</text>
          </g>
        );
      })}
      {/* Y axis label */}
      <text x={PX - 6} y={PY + 4} textAnchor="end" className="chart-axis-label">{maxCount}</text>
      <text x={PX - 6} y={H - PY + 4} textAnchor="end" className="chart-axis-label">0</text>
    </svg>
  );
}

export default function App() {
  const [mode, setMode] = useState("pipeline"); // "pipeline" | "paste"
  const [query, setQuery] = useState("");
  const [domain, setDomain] = useState("");
  const [pasteQuestion, setPasteQuestion] = useState("");
  const [pasteResponse, setPasteResponse] = useState("");
  const [loading, setLoading] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const elapsedRef = useRef(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [history, setHistory] = useState([]);
  const [settings, setSettings] = useState(defaultSettings);
  const [adminOpen, setAdminOpen] = useState(false);
  const [healthStatus, setHealthStatus] = useState("idle");
  const [pluginOpen, setPluginOpen] = useState(false);
  const [activeTab, setActiveTab] = useState("overview"); // overview|claims|linguistic|evidence

  // ── Elapsed timer while loading ─────────────────────────────────────────
  useEffect(() => {
    if (loading) {
      setElapsed(0);
      elapsedRef.current = setInterval(() => setElapsed((s) => s + 1), 1000);
    } else {
      clearInterval(elapsedRef.current);
    }
    return () => clearInterval(elapsedRef.current);
  }, [loading]);

  useEffect(() => {
    const saved = localStorage.getItem("hallu-settings");
    if (saved) {
      try { setSettings({ ...defaultSettings, ...JSON.parse(saved) }); } catch { setSettings(defaultSettings); }
    }
  }, []);

  const riskBucket = useMemo(() => {
    if (!result) return { label: "--", color: "var(--muted)" };
    const entry = riskLabels.find((item) => result.risk_score <= item.max);
    return entry || { label: "Critical", color: "#7f1d1d" };
  }, [result]);

  const historyLatency = useMemo(() => {
    if (!history.length) return 0;
    return Math.round(history.reduce((a, i) => a + i.latencyMs, 0) / history.length);
  }, [history]);

  // ── Paste from clipboard ────────────────────────────────────────────────
  const handlePasteFromClipboard = async () => {
    try {
      const text = await navigator.clipboard.readText();
      setPasteResponse(text);
    } catch {
      setError("Clipboard access denied. Please paste manually.");
    }
  };

  // ── Submit: pipeline mode ───────────────────────────────────────────────
  const submitPipeline = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError("");
    setActiveTab("overview");
    const controller = new AbortController();
    const tid = setTimeout(() => controller.abort(), settings.timeoutMs);
    const t0 = performance.now();
    try {
      const res = await fetch(`${settings.apiBaseUrl}/pipeline`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, domain: domain || settings.defaultDomain, min_score: settings.minScore }),
        signal: controller.signal,
      });
      if (!res.ok) throw new Error(`API error ${res.status}`);
      const data = await res.json();
      const latencyMs = Math.round(performance.now() - t0);
      setResult({ ...data, latencyMs });
      setHistory((prev) => [{ id: randomId(), query, domain: domain || settings.defaultDomain, action: data.action, riskScore: data.risk_score, riskLabel: data.risk_label || "", latencyMs, at: new Date().toLocaleTimeString(), mode: "pipeline" }, ...prev].slice(0, 20));
    } catch (err) {
      setError(err.message || "Failed to reach API");
    } finally {
      clearTimeout(tid);
      setLoading(false);
    }
  };

  // ── Submit: paste mode ──────────────────────────────────────────────────
  const submitPaste = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError("");
    setActiveTab("overview");
    const controller = new AbortController();
    const tid = setTimeout(() => controller.abort(), settings.timeoutMs);
    const t0 = performance.now();
    try {
      const res = await fetch(`${settings.apiBaseUrl}/analyze-paste`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: pasteQuestion, response: pasteResponse, domain: domain || settings.defaultDomain, min_score: settings.minScore }),
        signal: controller.signal,
      });
      if (!res.ok) throw new Error(`API error ${res.status}`);
      const data = await res.json();
      const latencyMs = Math.round(performance.now() - t0);
      setResult({ ...data, latencyMs });
      setHistory((prev) => [{ id: randomId(), query: pasteQuestion, domain: domain || settings.defaultDomain, action: data.action, riskScore: data.risk_score, riskLabel: data.risk_label || "", latencyMs, at: new Date().toLocaleTimeString(), mode: "paste" }, ...prev].slice(0, 20));
    } catch (err) {
      setError(err.message || "Failed to reach API");
    } finally {
      clearTimeout(tid);
      setLoading(false);
    }
  };

  const saveSettings = () => localStorage.setItem("hallu-settings", JSON.stringify(settings));
  const pingApi = async () => {
    setHealthStatus("checking");
    try {
      const r = await fetch(`${settings.apiBaseUrl}/metrics`);
      setHealthStatus(r.ok ? "ok" : "error");
    } catch { setHealthStatus("error"); }
  };

  const riskGauge = result ? Math.min(Math.max(result.risk_score, 0), 1) : 0;
  const minScore = settings.minScore || 0.35;
  const documents = result ? (result.documents || []) : [];
  const claimVerdicts = result ? (result.claim_verdicts || []) : [];
  const lingSignals = result ? (result.linguistic_signals || {}) : {};
  const ensembleBreakdown = result ? (result.ensemble_breakdown || {}) : {};
  const totalRuns = history.length;
  const avgRiskScore = totalRuns ? (history.reduce((sum, item) => sum + item.riskScore, 0) / totalRuns).toFixed(2) : "--";
  const avgLatencyMs = totalRuns ? Math.round(history.reduce((sum, item) => sum + item.latencyMs, 0) / totalRuns) : 0;
  const deliverRate = totalRuns ? Math.round((history.filter((item) => item.action === "deliver").length / totalRuns) * 100) : 0;
  const blockRate = totalRuns ? Math.round((history.filter((item) => item.action === "block").length / totalRuns) * 100) : 0;
  const lastRun = history[0];
  const healthLabel = healthStatus === "ok" ? "Online" : healthStatus === "error" ? "Offline" : healthStatus === "checking" ? "Checking" : "Unknown";

  return (
    <div className="app">
      <header className="topbar">
        <div>
          <p className="eyebrow">Medical AI Hallucination Detection Engine</p>
          <h1>HalluGuard Medical</h1>
        </div>
        <div className="topbar-status">
          <span className={`status-dot ${loading ? "pulse" : ""}`} />
          <span>{loading ? "Analyzing…" : "Ready"}</span>
        </div>
      </header>

      <main className="layout">
        {/* ═══ DASHBOARD HERO ═══ */}
        <section className="panel panel-hero">
          <div className="hero-head">
            <div>
              <p className="eyebrow">Operations Console</p>
              <h2>Medical Risk & Reliability Dashboard</h2>
              <p className="hero-subtitle">Track clinical decision quality, retrieval strength, and latency across your medical analyses.</p>
            </div>
            <div className="hero-actions">
              <button className="ghost" type="button" onClick={pingApi}>Check API Health</button>
              <button type="button" onClick={() => setAdminOpen(true)}>Open Admin</button>
            </div>
          </div>

          <div className="hero-grid">
            <div className="hero-primary">
              <span className="signal-badge">Live Risk</span>
              <div className="hero-risk">
                <span className="hero-risk-value">{result ? result.risk_score.toFixed(2) : "--"}</span>
                <span className="hero-risk-label" style={{ color: riskBucket.color }}>{result ? (result.risk_label || riskBucket.label) : "Awaiting run"}</span>
              </div>
              <p className="hero-copy">
                Latest decision: <strong>{result ? actionLabels[result.action] : "No decision yet"}</strong>.
                {result ? ` Latency ${result.latencyMs} ms.` : " Run a pipeline query or paste a response to generate a decision."}
              </p>
              <div className="hero-tags">
                <span className="tag">Domain: {domain || settings.defaultDomain}</span>
                <span className="tag">Min score: {minScore.toFixed(2)}</span>
                <span className={`tag ${healthStatus}`}>API: {healthLabel}</span>
              </div>
            </div>

            <div className="hero-side">
              <div className="kpi-grid">
                <div className="kpi-card">
                  <span className="kpi-label">Total analyses</span>
                  <span className="kpi-value">{totalRuns}</span>
                  <span className="kpi-meta">Last run {lastRun ? lastRun.at : "--"}</span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Average risk</span>
                  <span className="kpi-value">{avgRiskScore}</span>
                  <span className="kpi-meta">21-signal ensemble</span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Avg latency</span>
                  <span className="kpi-value">{avgLatencyMs ? `${avgLatencyMs} ms` : "--"}</span>
                  <span className="kpi-meta">Pipeline + retrieval</span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Routing mix</span>
                  <span className="kpi-value">{deliverRate}% / {blockRate}%</span>
                  <span className="kpi-meta">Deliver vs Block</span>
                </div>
              </div>

              <div className="hero-activity">
                <h3>Recent activity</h3>
                {history.length ? (
                  <div className="activity-list">
                    {history.slice(0, 3).map((item) => (
                      <div key={item.id} className="activity-item">
                        <div>
                          <p className="activity-title">{item.query.length > 70 ? `${item.query.slice(0, 70)}...` : item.query}</p>
                          <p className="activity-meta">{item.domain} • {item.at}</p>
                        </div>
                        <span className={`activity-pill ${item.action}`}>{item.action}</span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="muted">No activity yet. Run an analysis to populate the feed.</p>
                )}
              </div>

              <div className="system-status">
                <h3>System snapshot</h3>
                <div className="status-grid">
                  <div><span>API base</span><strong>{settings.apiBaseUrl}</strong></div>
                  <div><span>Default domain</span><strong>{settings.defaultDomain}</strong></div>
                  <div><span>Timeout</span><strong>{settings.timeoutMs} ms</strong></div>
                  <div><span>Min score</span><strong>{minScore.toFixed(2)}</strong></div>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* ═══ CHARTS ROW ═══ */}
        <section className="panel panel-charts">
          <div className="panel-header">
            <h2>Analytics</h2>
            <span className="meta">{history.length} data points</span>
          </div>
          <div className="charts-grid">
            <div className="chart-card">
              <div className="chart-card-head">
                <h3>Risk Trend</h3>
                <span className="chart-subtitle">Score per analysis (0–1)</span>
              </div>
              <RiskTrendChart history={history} />
            </div>
            <div className="chart-card">
              <div className="chart-card-head">
                <h3>Action Mix</h3>
                <span className="chart-subtitle">Routing decision distribution</span>
              </div>
              <ActionMixChart history={history} />
            </div>
            <div className="chart-card">
              <div className="chart-card-head">
                <h3>Latency Distribution</h3>
                <span className="chart-subtitle">Response time buckets</span>
              </div>
              <LatencyDistChart history={history} />
            </div>
          </div>
        </section>

        {/* ═══ LEFT: Input Panel ═══ */}
        <section className="panel panel-form">
          {/* Mode Switch */}
          <div className="mode-switch">
            <button className={`mode-btn ${mode === "pipeline" ? "active" : ""}`} onClick={() => setMode("pipeline")} type="button">
              Pipeline Mode
            </button>
            <button className={`mode-btn ${mode === "paste" ? "active" : ""}`} onClick={() => setMode("paste")} type="button">
              Paste & Analyze
            </button>
          </div>

          <div className="panel-header">
            <h2>{mode === "pipeline" ? "Query Studio" : "Paste ChatGPT Response"}</h2>
            <button className="ghost" type="button" onClick={() => setAdminOpen((p) => !p)}>
              {adminOpen ? "Hide admin" : "Admin"}
            </button>
          </div>

          {/* ── Pipeline Mode Form ──────────────────────────── */}
          {mode === "pipeline" && (
            <form onSubmit={submitPipeline} className="form">
              <label>
                <span>Query</span>
                <textarea value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Ask a factual question to test the pipeline." rows={4} required />
              </label>
              <label>
                <span>Domain</span>
                <input value={domain} onChange={(e) => setDomain(e.target.value)} placeholder="medical, pharmaceutical, clinical" />
              </label>
              <div className="actions">
                <button type="submit" disabled={loading}>{loading ? "Analyzing…" : "Run Pipeline"}</button>
                <button type="button" className="ghost" onClick={() => { setQuery(""); setDomain(""); }}>Clear</button>
              </div>
            </form>
          )}

          {/* ── Paste Mode Form ─────────────────────────────── */}
          {mode === "paste" && (
            <form onSubmit={submitPaste} className="form">
              <label>
                <span>Original Question</span>
                <textarea value={pasteQuestion} onChange={(e) => setPasteQuestion(e.target.value)} placeholder="What question did you ask ChatGPT?" rows={2} required />
              </label>
              <label>
                <span>ChatGPT Response</span>
                <div className="paste-area">
                  <textarea value={pasteResponse} onChange={(e) => setPasteResponse(e.target.value)} placeholder="Paste the ChatGPT response here…" rows={8} required />
                  <button type="button" className="paste-btn" onClick={handlePasteFromClipboard} title="Paste from clipboard">
                    📋 Paste
                  </button>
                </div>
              </label>
              <label>
                <span>Domain</span>
                <input value={domain} onChange={(e) => setDomain(e.target.value)} placeholder="medical, pharmaceutical, clinical" />
              </label>
              <div className="actions">
                <button type="submit" disabled={loading}>{loading ? "Analyzing…" : "Analyze for Hallucinations"}</button>
                <button type="button" className="ghost" onClick={() => { setPasteQuestion(""); setPasteResponse(""); setDomain(""); }}>Clear</button>
              </div>
            </form>
          )}

          {error && <div className="error">{error}</div>}

          {/* ── Admin Panel ─────────────────────────────────── */}
          {adminOpen && (
            <div className="admin">
              <h3>Admin panel</h3>
              <label><span>API base URL</span><input value={settings.apiBaseUrl} onChange={(e) => setSettings((p) => ({ ...p, apiBaseUrl: e.target.value }))} /></label>
              <label><span>Default domain</span><input value={settings.defaultDomain} onChange={(e) => setSettings((p) => ({ ...p, defaultDomain: e.target.value }))} /></label>
              <label><span>Timeout (ms)</span><input type="number" min="1000" step="1000" value={settings.timeoutMs} onChange={(e) => setSettings((p) => ({ ...p, timeoutMs: Number(e.target.value) }))} /></label>
              <label><span>Retrieval min score</span><input type="number" min="0" max="1" step="0.01" value={settings.minScore} onChange={(e) => setSettings((p) => ({ ...p, minScore: Number(e.target.value) }))} /></label>
              <label className="toggle"><input type="checkbox" checked={settings.showRaw} onChange={(e) => setSettings((p) => ({ ...p, showRaw: e.target.checked }))} /><span>Show raw JSON</span></label>
              <div className="admin-actions">
                <button type="button" onClick={saveSettings}>Save</button>
                <button type="button" className="ghost" onClick={pingApi}>Check API</button>
                <span className={`health ${healthStatus}`}>{healthStatus === "idle" ? "Idle" : healthStatus === "checking" ? "…" : healthStatus === "ok" ? "Online" : "Offline"}</span>
              </div>
            </div>
          )}

          {/* ── Guided Prompts ──────────────────────────────── */}
          {mode === "pipeline" && (
            <div className="helper">
              <h3>Guided prompts</h3>
              <p className="muted">Test risk routing, verification, and gating.</p>
              <div className="preset-grid">
                {presets.map((p) => (
                  <button key={p.label} type="button" className="preset" onClick={() => { setQuery(p.query); setDomain(p.domain); }}>
                    <span>{p.label}</span>
                    <small>{p.query}</small>
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* ── Paste tips ──────────────────────────────────── */}
          {mode === "paste" && (
            <div className="helper">
              <h3>How to use Paste & Analyze</h3>
              <ol className="paste-tips">
                <li>Ask ChatGPT a factual question</li>
                <li>Copy the response</li>
                <li>Paste it here (or click 📋 Paste)</li>
                <li>Enter the original question above</li>
                <li>Click "Analyze for Hallucinations"</li>
              </ol>
              <p className="muted">Our engine will decompose the response into medical claims, verify each against our clinical knowledge base, run linguistic hallucination analysis, and score with a 21-signal ensemble model.</p>
            </div>
          )}

          {/* ── Plugin ──────────────────────────────────────── */}
          <div className="helper">
            <div className="panel-header compact">
              <h3>Chrome Extension</h3>
              <button type="button" className="ghost" onClick={() => setPluginOpen((p) => !p)}>{pluginOpen ? "Hide" : "Show"}</button>
            </div>
            {pluginOpen && (
              <div className="plugin-steps">
                <p className="muted">Load the Chrome extension to analyze ChatGPT responses directly.</p>
                <ol><li>chrome://extensions → Developer mode</li><li>Load unpacked → select extension/</li><li>Open chatgpt.com and use the popup</li></ol>
              </div>
            )}
          </div>
        </section>

        {/* ═══ RIGHT: Output Panel ═══ */}
        <section className="panel panel-output">
          <div className="panel-header">
            <h2>Analysis Results</h2>
            <span className="meta">
              {result?.mode === "paste" ? "📋 Paste Analysis" : "🔬 Pipeline"} • Avg {historyLatency} ms
            </span>
          </div>

          {/* ── Loading Overlay ─────────────────────────────── */}
          {loading && (
            <div className="loader-overlay">
              <div className="loader-card">
                <div className="spinner" />
                <h3 className="loader-title">Analyzing for Hallucinations</h3>
                <p className="loader-elapsed">{elapsed}s elapsed</p>
                <div className="loader-steps">
                  {[
                    { label: "Classifying domain & risk", t: 0 },
                    { label: "Retrieving reference documents", t: 8 },
                    { label: "Expanding queries & re-ranking", t: 20 },
                    { label: "Decomposing claims", t: 35 },
                    { label: "Verifying via NLI (5 docs × 8 claims)", t: 55 },
                    { label: "Running linguistic analysis", t: 80 },
                    { label: "Computing 21-signal ensemble score", t: 100 },
                    { label: "Generating safe response", t: 120 },
                  ].map((step, i) => (
                    <div key={i} className={`loader-step ${elapsed >= step.t ? "active" : ""}`}>
                      <span className="step-dot">{elapsed >= step.t ? "✓" : (i + 1)}</span>
                      <span className="step-label">{step.label}</span>
                    </div>
                  ))}
                </div>
                <p className="loader-hint">Multi-pass retrieval + NLI verification takes 1–3 min. Your results will be thorough.</p>
              </div>
            </div>
          )}

          {/* Risk + Action cards */}
          <div className="output-grid">
            <div className="card">
              <p className="label">Risk Score</p>
              <div className="gauge" style={{ "--risk": riskGauge, "--risk-color": riskBucket.color }}>
                <div className="gauge-core">
                  <span className="gauge-number">{result ? result.risk_score.toFixed(2) : "--"}</span>
                  <small style={{ color: riskBucket.color }}>{result ? (result.risk_label || riskBucket.label) : "--"}</small>
                </div>
              </div>
              {result?.confidence > 0 && (
                <p className="footnote">Confidence: {(result.confidence * 100).toFixed(0)}%</p>
              )}
              <p className="footnote">Thresholds: 0.2 / 0.35 / 0.55 / 0.75</p>
            </div>
            <div className="card">
              <p className="label">Action</p>
              <h3 className={`action ${result ? result.action : ""}`}>
                {result ? actionLabels[result.action] : "--"}
              </h3>
              <p className="latency">Latency {result ? result.latencyMs : "--"} ms</p>
              <div className="latency-bar"><div className="latency-fill" style={{ width: `${result ? Math.min(result.latencyMs / 60, 100) : 0}%` }} /></div>
              {result?.top_risk_factors?.length > 0 && (
                <div className="risk-factors">
                  <p className="label" style={{marginTop: 12}}>Top Risk Factors</p>
                  {result.top_risk_factors.map((f, i) => <span key={i} className="chip risk-chip">⚠️ {f}</span>)}
                </div>
              )}
            </div>
          </div>

          {/* Tab navigation */}
          <div className="tabs">
            <button className={`tab ${activeTab === "overview" ? "active" : ""}`} onClick={() => setActiveTab("overview")}>Overview</button>
            <button className={`tab ${activeTab === "claims" ? "active" : ""}`} onClick={() => setActiveTab("claims")}>Claims ({claimVerdicts.length || (result?.claims?.length || 0)})</button>
            <button className={`tab ${activeTab === "linguistic" ? "active" : ""}`} onClick={() => setActiveTab("linguistic")}>Linguistic</button>
            <button className={`tab ${activeTab === "evidence" ? "active" : ""}`} onClick={() => setActiveTab("evidence")}>Evidence ({documents.length})</button>
          </div>

          {/* ── Overview Tab ──────────────────────────────── */}
          {activeTab === "overview" && (
            <div className="tab-content">
              <div className="card wide">
                <p className="label">Final Response</p>
                <pre className="output-text">{result ? result.output : "Run a query or paste a response to see the analysis."}</pre>
              </div>
              {/* Ensemble breakdown mini-bars */}
              {result && Object.keys(ensembleBreakdown).length > 0 && (
                <div className="card wide">
                  <p className="label">21-Signal Ensemble Breakdown</p>
                  <div className="signal-grid">
                    {Object.entries(ensembleBreakdown).sort((a, b) => b[1].contribution - a[1].contribution).map(([key, val]) => (
                      <div key={key} className="signal-row">
                        <span className="signal-name">{key.replace(/_/g, " ")}</span>
                        <div className="signal-bar-track">
                          <div className="signal-bar-fill" style={{ width: `${Math.min(val.raw * 100, 100)}%`, background: val.raw > 0.6 ? "#dc2626" : val.raw > 0.35 ? "#b45309" : "#15803d" }} />
                        </div>
                        <span className="signal-val">{val.raw.toFixed(2)}</span>
                        <span className="signal-weight">×{val.weight}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* ── Claims Tab ────────────────────────────────── */}
          {activeTab === "claims" && (
            <div className="tab-content">
              {claimVerdicts.length > 0 ? (
                <div className="claim-list">
                  {claimVerdicts.map((v, i) => (
                    <div key={i} className={`claim-card verdict-${v.verdict}`}>
                      <div className="claim-header">
                        <span className="claim-icon">{verdictIcons[v.verdict] || "❓"}</span>
                        <span className="claim-verdict">{v.verdict.toUpperCase()}</span>
                        <span className="claim-type">{v.claim_type}</span>
                      </div>
                      <p className="claim-text">{v.claim_text}</p>
                      <div className="claim-scores">
                        <div className="claim-score-item">
                          <span>Support</span>
                          <div className="mini-bar"><div className="mini-fill" style={{ width: `${v.support_score * 100}%`, background: v.support_score >= 0.5 ? "#15803d" : "#dc2626" }} /></div>
                          <span>{v.support_score.toFixed(2)}</span>
                        </div>
                        <div className="claim-score-item">
                          <span>Contradiction</span>
                          <div className="mini-bar"><div className="mini-fill" style={{ width: `${v.contradiction_score * 100}%`, background: v.contradiction_score >= 0.5 ? "#dc2626" : "#15803d" }} /></div>
                          <span>{v.contradiction_score.toFixed(2)}</span>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              ) : result?.claims?.length > 0 ? (
                <div className="chips">{result.claims.map((c, i) => (
                  <div key={i} className="claim-card">
                    <div className="claim-header"><span className="claim-type">{c.type}</span><span className="claim-verdict">conf: {c.confidence.toFixed(2)}</span></div>
                    <p className="claim-text">{c.text}</p>
                  </div>
                ))}</div>
              ) : (
                <p className="muted">No claims extracted yet.</p>
              )}
            </div>
          )}

          {/* ── Linguistic Tab ────────────────────────────── */}
          {activeTab === "linguistic" && (
            <div className="tab-content">
              {Object.keys(lingSignals).length > 0 ? (
                <div className="ling-grid">
                  {Object.entries(lingSignals).sort((a, b) => b[1] - a[1]).map(([key, val]) => (
                    <div key={key} className="ling-card">
                      <div className="ling-header">
                        <span className="ling-name">{key.replace(/_/g, " ").replace(" score", "")}</span>
                        <span className="ling-val" style={{ color: val > 0.5 ? "#dc2626" : val > 0.25 ? "#b45309" : "#15803d" }}>{val.toFixed(2)}</span>
                      </div>
                      <div className="ling-bar"><div className="ling-fill" style={{ width: `${val * 100}%`, background: val > 0.5 ? "#dc2626" : val > 0.25 ? "#b45309" : "#15803d" }} /></div>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="muted">No linguistic analysis available yet.</p>
              )}
            </div>
          )}

          {/* ── Evidence Tab ──────────────────────────────── */}
          {activeTab === "evidence" && (
            <div className="tab-content">
              <div className="explain-header">
                <span>Min score: {minScore.toFixed(2)}</span>
                <span>Retrieved: {documents.length}</span>
              </div>
              {documents.length ? (
                <div className="explain-list">
                  {documents.map((doc) => (
                    <div key={doc.id} className="explain-item">
                      <div>
                        <p className="explain-id">{doc.id}</p>
                        <p className="explain-text">{doc.text}</p>
                      </div>
                      <div className="explain-score">
                        <span>{doc.score.toFixed(2)}</span>
                        <small>{doc.score >= minScore ? "Accepted" : "Below threshold"}</small>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="muted">No documents retrieved.</p>
              )}
            </div>
          )}

          {settings.showRaw && result && <pre className="raw">{JSON.stringify(result, null, 2)}</pre>}
        </section>

        {/* ═══ BOTTOM: History ═══ */}
        <section className="panel panel-history">
          <div className="panel-header">
            <h2>Analysis History</h2>
            <span className="meta">Last {history.length}</span>
          </div>
          <div className="history">
            {history.length ? history.map((item) => (
              <div key={item.id} className="history-item">
                <div>
                  <p className="history-query">{item.mode === "paste" ? "📋 " : "🔬 "}{item.query}</p>
                  <p className="history-meta">{item.domain} • {item.at}</p>
                </div>
                <div className="history-metrics">
                  <span className={`pill ${item.action}`}>{item.action}</span>
                  <span className="pill neutral">{item.riskScore.toFixed(2)}</span>
                  {item.riskLabel && <span className="pill neutral">{item.riskLabel}</span>}
                  <span className="pill neutral">{item.latencyMs} ms</span>
                </div>
              </div>
            )) : (
              <p className="muted">No analyses yet. Run a pipeline query or paste a ChatGPT response to begin.</p>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}
