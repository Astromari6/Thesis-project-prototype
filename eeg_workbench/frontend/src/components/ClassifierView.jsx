import { useEffect, useState } from "react";
import { api } from "../api";

const pct = (v) => `${(v * 100).toFixed(1)}%`;

function Confusion({ classes, matrix }) {
  return (
    <table className="confusion">
      <thead>
        <tr><th></th><th colSpan={classes.length} className="center">predicted</th></tr>
        <tr><th>actual</th>{classes.map((c) => <th key={c}>{c}</th>)}</tr>
      </thead>
      <tbody>
        {matrix.map((row, i) => {
          const total = row.reduce((a, b) => a + b, 0) || 1;
          return (
            <tr key={classes[i]}>
              <th>{classes[i]}</th>
              {row.map((v, j) => (
                <td key={j} style={{ background: `color-mix(in srgb, var(--signal) ${Math.round((v / total) * 70)}%, transparent)` }}>{v}</td>
              ))}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

export default function ClassifierView({ checkedIds, classifiers, featureSets, onUse }) {
  const [labels, setLabels] = useState({});
  const [chosen, setChosen] = useState([]);
  const [picked, setPicked] = useState([]);
  const [featureSet, setFeatureSet] = useState("log_power");
  const [epochS, setEpochS] = useState(2);
  const [cv, setCv] = useState("events");
  const [folds, setFolds] = useState(5);
  const [res, setRes] = useState(null);
  const [inspect, setInspect] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  useEffect(() => { setPicked(classifiers.map((c) => c.key)); }, [classifiers]);

  const idsKey = checkedIds.join(",");
  useEffect(() => {
    setRes(null);
    if (!checkedIds.length) { setLabels({}); setChosen([]); return; }
    api.get(`/ml/labels?session_ids=${idsKey}`)
      .then((l) => { setLabels(l); setChosen(Object.keys(l)); })
      .catch((e) => setErr(e.message));
  }, [idsKey]);   // eslint-disable-line react-hooks/exhaustive-deps

  const toggle = (list, setList, v) => setList(list.includes(v) ? list.filter((x) => x !== v) : [...list, v]);

  async function run() {
    setBusy(true); setErr("");
    try {
      const r = await api.post("/ml/compare", {
        session_ids: checkedIds, classifiers: picked, labels: chosen, epoch_s: epochS,
        feature_set: featureSet, cv_mode: cv, folds });
      setRes(r);
      const best = [...r.results].filter((x) => !x.error).sort((a, b) => b.accuracy - a.accuracy)[0];
      setInspect(best ? best.key : null);
    } catch (e) { setErr(e.message); setRes(null); }
    finally { setBusy(false); }
  }

  const ranked = res ? [...res.results].sort((a, b) => (b.accuracy ?? -1) - (a.accuracy ?? -1)) : [];
  const shown = res?.results.find((r) => r.key === inspect && !r.error);

  if (!checkedIds.length) {
    return (
      <section className="panel">
        <div className="empty">Tick one or more sessions in the sidebar. The classifiers learn from the
          labelled events (for example rest / load, or T1 / T2) stored with them.</div>
      </section>
    );
  }

  return (
    <section className="panel">
      <div className="setup">
        <fieldset>
          <legend>Classes to separate</legend>
          {Object.entries(labels).map(([l, n]) => (
            <label key={l} className="check">
              <input type="checkbox" checked={chosen.includes(l)} onChange={() => toggle(chosen, setChosen, l)} />
              {l} <span className="muted">{n} events</span>
            </label>
          ))}
          {!Object.keys(labels).length && <span className="muted">The ticked sessions have no events.</span>}
        </fieldset>
        <fieldset>
          <legend>Classifiers</legend>
          {classifiers.map((c) => (
            <label key={c.key} className="check">
              <input type="checkbox" checked={picked.includes(c.key)} onChange={() => toggle(picked, setPicked, c.key)} />
              {c.name}
            </label>
          ))}
        </fieldset>
        <fieldset>
          <legend>Features and validation</legend>
          <label className="field">Features
            <select value={featureSet} onChange={(e) => setFeatureSet(e.target.value)}>
              {featureSets.map((f) => <option key={f.key} value={f.key}>{f.name}</option>)}
            </select>
          </label>
          <label className="field">Epoch length
            <select value={epochS} onChange={(e) => setEpochS(+e.target.value)}>
              {[1, 2, 4].map((v) => <option key={v} value={v}>{v} s</option>)}
            </select>
          </label>
          <label className="field">Cross-validation
            <select value={cv} onChange={(e) => setCv(e.target.value)}>
              <option value="events">Hold out whole events</option>
              <option value="sessions" disabled={checkedIds.length < 2}>Leave one session out</option>
            </select>
          </label>
          {cv === "events" && (
            <label className="field">Folds
              <select value={folds} onChange={(e) => setFolds(+e.target.value)}>
                {[3, 5, 10].map((v) => <option key={v}>{v}</option>)}
              </select>
            </label>
          )}
        </fieldset>
      </div>
      <div className="actions">
        <button className="btn primary" disabled={busy || picked.length === 0 || chosen.length < 2} onClick={run}>
          {busy ? "Training…" : `Compare ${picked.length} classifier${picked.length === 1 ? "" : "s"}`}
        </button>
        {chosen.length < 2 && <span className="muted">Pick at least two classes.</span>}
      </div>
      {err && <p className="notice error">{err}</p>}

      {res && (
        <>
          <p className="summary">
            {res.n_epochs} epochs of {res.epoch_s} s, {res.n_features} features from {res.channels.length} channels.
            Classes: {Object.entries(res.class_counts).map(([c, n]) => `${c} (${n})`).join(", ")}.
            Always guessing the biggest class scores {pct(res.chance_level)}.
          </p>

          <div className="bars" role="list">
            {ranked.map((r) => (
              <div key={r.key} className={`bar-row ${inspect === r.key ? "sel" : ""}`} role="listitem">
                <button className="name" onClick={() => !r.error && setInspect(r.key)}>{r.name}</button>
                <div className="track">
                  {!r.error && <i style={{ width: `${r.accuracy * 100}%` }} />}
                  <b className="chance" style={{ left: `${res.chance_level * 100}%` }} title="majority-class baseline" />
                </div>
                <span className="val">{r.error ? "failed" : pct(r.accuracy)}</span>
              </div>
            ))}
          </div>

          <table>
            <thead>
              <tr><th>Classifier</th><th>Accuracy</th><th>Balanced</th><th>F1 (macro)</th><th>Fold spread</th><th>Train time</th><th></th></tr>
            </thead>
            <tbody>
              {ranked.map((r) => r.error ? (
                <tr key={r.key}><td>{r.name}</td><td colSpan="6" className="muted">{r.error}</td></tr>
              ) : (
                <tr key={r.key} className={inspect === r.key ? "sel" : ""}>
                  <td>{r.name}</td><td>{pct(r.accuracy)}</td><td>{pct(r.balanced_accuracy)}</td>
                  <td>{r.f1_macro.toFixed(3)}</td><td>±{(r.fold_std * 100).toFixed(1)} pts ({r.folds} folds)</td>
                  <td>{r.fit_seconds.toFixed(2)} s</td>
                  <td className="row-actions">
                    <button className="btn small" onClick={() => setInspect(r.key)}>Inspect</button>
                    <button className="btn small" onClick={() => onUse({ key: r.key, name: r.name })}>Use for workload</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>

          {shown && (
            <div className="inspect">
              <h3>{shown.name}: ([LDA] work in progess...</h3>
              <Confusion classes={res.classes} matrix={shown.confusion} />
            </div>
          )}
          <p className="hint">
            {res.cv_mode === "sessions"
              ? "Each session was held out in turn and predicted by a model trained on the others: a test of generalising to a new recording."
              : "Mixing them would make the model's scores look artificially better than they really are. Because there are only a few events, the results can bounce around a lot, so check how much the scores vary across different test runs before deciding which model is best"}
            {" "}.
          </p>
        </>
      )}
    </section>
  );
}
