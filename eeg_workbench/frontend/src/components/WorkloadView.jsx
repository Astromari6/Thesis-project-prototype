import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { TimeChart, scaleColor } from "./charts.jsx";

const levelOf = (s) => (s < 35 ? "low" : s < 65 ? "moderate" : "high");

export default function WorkloadView({ session, sessions, checkedIds, classifiers, preferred }) {
  const [method, setMethod] = useState("index");
  const [windowS, setWindowS] = useState(4);
  const [stepS, setStepS] = useState(1);
  const [baseline, setBaseline] = useState("");
  const [clf, setClf] = useState("lda");
  const [positive, setPositive] = useState("");
  const [labels, setLabels] = useState({});
  const [events, setEvents] = useState([]);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [hover, setHover] = useState(null);
  const [cmp, setCmp] = useState(null);
  const runId = useRef(0);

  useEffect(() => {
    if (preferred) { setMethod("ml"); setClf(preferred.key); }
  }, [preferred]);

  useEffect(() => {          // event shading for the chart
    api.get(`/sessions/${session.id}/events`).then((ev) => {
      const sr = session.sample_rate;
      setEvents(ev.map((e) => ({ ...e, t_start: e.sample_index / sr, t_end: (e.sample_index + e.duration_samples) / sr })));
    }).catch(() => setEvents([]));
  }, [session.id, session.sample_rate]);

  const trainKey = checkedIds.join(",");
  useEffect(() => {          // labels available in the training sessions
    if (!checkedIds.length) { setLabels({}); return; }
    api.get(`/ml/labels?session_ids=${trainKey}`).then((l) => {
      setLabels(l);
      setPositive((p) => (p in l ? p : "load" in l ? "load" : Object.keys(l)[0] || ""));
    }).catch(() => setLabels({}));
  }, [trainKey]);   // eslint-disable-line react-hooks/exhaustive-deps

  async function run() {
    const id = ++runId.current;
    setBusy(true); setErr(""); setHover(null);
    try {
      const r = method === "index"
        ? await api.get(`/sessions/${session.id}/workload?window_s=${windowS}&step_s=${stepS}` +
                        (baseline ? `&baseline_s=${baseline}` : ""))
        : await api.post("/ml/timeline", {
            train_session_ids: checkedIds, target_session_id: session.id, classifier: clf,
            positive_label: positive, epoch_s: windowS, step_s: stepS });
      if (id === runId.current) setResult(r);
    } catch (e) { if (id === runId.current) { setErr(e.message); setResult(null); } }
    finally { if (id === runId.current) setBusy(false); }
  }

  useEffect(() => {          // the index method is cheap, so it recomputes as settings change
    setResult(null);
    if (method === "index") run();
  }, [session.id, method, windowS, stepS, baseline]);   // eslint-disable-line react-hooks/exhaustive-deps

  async function compare() {
    setErr("");
    try { setCmp(await api.get(`/workload/compare?session_ids=${trainKey}`)); }
    catch (e) { setErr(e.message); }
  }

  const sum = result?.summary;
  const shown = hover && hover.score != null ? hover.score : sum?.mean_score;
  const caption = hover ? `at ${hover.t.toFixed(1)} s${hover.label ? ` · ${hover.label}` : ""}` : "session mean";
  const labelRows = result ? Object.entries(result.by_label) : [];
  const clfName = classifiers.find((c) => c.key === clf)?.name;

  return (
    <section className="panel">
      <div className="toolbar wrap">
        <div className="seg" role="group" aria-label="Method">
          <button className={method === "index" ? "on" : ""} onClick={() => setMethod("index")}>Theta / alpha index</button>
          <button className={method === "ml" ? "on" : ""} onClick={() => setMethod("ml")}>Trained classifier</button>
        </div>
        <label className="inline">{method === "ml" ? "Epoch" : "Window"}
          <select value={windowS} onChange={(e) => setWindowS(+e.target.value)}>
            {(method === "ml" ? [1, 2, 4] : [2, 4, 8, 16]).map((v) => <option key={v} value={v}>{v} s</option>)}
          </select>
        </label>
        <label className="inline">Step
          <select value={stepS} onChange={(e) => setStepS(+e.target.value)}>
            {[0.5, 1, 2, 5].map((v) => <option key={v} value={v}>{v} s</option>)}
          </select>
        </label>
        {method === "index" && (
          <label className="inline">Baseline
            <select value={baseline} onChange={(e) => setBaseline(e.target.value)}>
              <option value="">whole session</option>
              <option value="30">first 30 s</option>
              <option value="60">first 60 s</option>
              <option value="120">first 2 min</option>
            </select>
          </label>
        )}
      </div>

      {method === "ml" && (
        <div className="toolbar wrap sub">
          <label className="inline">Classifier
            <select value={clf} onChange={(e) => setClf(e.target.value)}>
              {classifiers.map((c) => <option key={c.key} value={c.key}>{c.name}</option>)}
            </select>
          </label>
          <label className="inline">High-load class
            <select value={positive} onChange={(e) => setPositive(e.target.value)}>
              {Object.keys(labels).map((l) => <option key={l}>{l}</option>)}
            </select>
          </label>
          <span className="hint tight">
            Trained on {checkedIds.length ? `${checkedIds.length} checked session${checkedIds.length > 1 ? "s" : ""}` : "no sessions yet"} (tick sessions in the sidebar).
          </span>
          <button className="btn primary" disabled={busy || !checkedIds.length || !positive} onClick={run}>
            {busy ? "Working…" : "Train and score"}
          </button>
        </div>
      )}

      {err && <p className="notice error">{err}</p>}
      {result?.in_training && (
        <p className="notice warn">This session is part of the training set, so these scores flatter the classifier.
          Untick it in the sidebar and train on other sessions for an honest read.</p>
      )}

      <div className="readout-row">
        <div className="readout" aria-live="polite">
          <div className="big" style={{ color: shown != null ? undefined : "var(--muted)" }}>
            {shown != null ? Math.round(shown) : busy ? "…" : "–"}
          </div>
          <div className="cap">
            workload score{shown != null && <> · <strong>{levelOf(shown)}</strong></>}
            <br />{caption}
          </div>
        </div>
        <dl className="facts">
          <div><dt>High-load time</dt><dd>{sum?.high_load_fraction != null ? `${Math.round(sum.high_load_fraction * 100)}%` : "–"}</dd></div>
          {method === "index" && <div><dt>Mean index</dt><dd>{sum?.mean_index != null ? sum.mean_index.toFixed(3) : "–"}</dd></div>}
          {method === "index" && result && (
            <div><dt>Frontal / parietal</dt><dd>{result.frontal_channels.length} / {result.parietal_channels.length} ch</dd></div>
          )}
          {method === "ml" && <div><dt>Model</dt><dd>{clfName}</dd></div>}
        </dl>
      </div>

      {result && <TimeChart points={result.points} events={events} hover={hover} onHover={setHover} />}
      {!result && !err && <div className="empty">{busy ? "Computing…" : method === "ml" ? "Choose a classifier and press Train and score." : ""}</div>}

      {labelRows.length > 0 && (
        <div className="by-label">
          <h3>By labelled segment</h3>
          <table>
            <thead><tr><th>Label</th><th>Windows</th><th>Mean score</th><th></th></tr></thead>
            <tbody>
              {labelRows.map(([l, v]) => (
                <tr key={l}>
                  <td>{l}</td><td>{v.windows}</td><td>{v.mean_score.toFixed(0)}</td>
                  <td><span className="meter"><i style={{ width: `${v.mean_score}%`, background: scaleColor(v.mean_score / 100) }} /></span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="compare">
        <h3>Compare datasets</h3>
        <p className="hint">Mean theta/alpha index and score for every ticked session, plus each labelled segment.</p>
        <button className="btn" disabled={!checkedIds.length} onClick={compare}>Compare {checkedIds.length || ""} ticked session{checkedIds.length === 1 ? "" : "s"}</button>
        {cmp && (
          <table>
            <thead><tr><th>Session</th><th>Subject</th><th>Duration</th><th>Mean index</th><th>Mean score</th><th>By segment</th></tr></thead>
            <tbody>
              {cmp.map((c) => (
                <tr key={c.session_id}>
                  <td>#{c.session_id}</td><td>{c.subject_id}</td>
                  {c.error ? <td colSpan="4" className="muted">{c.error}</td> : (
                    <>
                      <td>{Math.round(c.duration_s)} s</td>
                      <td>{c.summary.mean_index?.toFixed(3)}</td>
                      <td>{c.summary.mean_score?.toFixed(0)}</td>
                      <td>{Object.entries(c.by_label).map(([l, v]) => `${l} ${v.mean_score.toFixed(0)}`).join(" · ") || "–"}</td>
                    </>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <p className="hint">The theta/alpha index is a rough research measure of mental effort. So, as you think harder, certain brainwaves at the front of your head usually go up while others toward the back go down. The 0–100 score is calculated against your own starting baseline. It  only tracks changes within a single session. It can't be used to compare different people or different headsets. .</p>
    </section>
  );
}
