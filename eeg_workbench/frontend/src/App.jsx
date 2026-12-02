import { useCallback, useEffect, useRef, useState } from "react";
import { api, getKey, setKey } from "./api";
import SignalView from "./components/SignalView.jsx";
import WorkloadView from "./components/WorkloadView.jsx";
import ClassifierView from "./components/ClassifierView.jsx";
import DataView from "./components/DataView.jsx";
import { fmtTime } from "./components/charts.jsx";

const TABS = [["signal", "Signal"], ["workload", "Workload"], ["classify", "Classifiers"], ["data", "Add data"]];

export default function App() {
  const [sessions, setSessions] = useState([]);
  const [activeId, setActiveId] = useState(null);
  const [checked, setChecked] = useState([]);
  const [tab, setTab] = useState("data");
  const [error, setError] = useState("");
  const [keyDraft, setKeyDraft] = useState(getKey());
  const [meta, setMeta] = useState({ classifiers: [], feature_sets: [] });
  const [preferred, setPreferred] = useState(null);
  const firstLoad = useRef(true);

  const refresh = useCallback(async (selectId) => {
    try {
      const list = await api.get("/sessions");
      setSessions(list);
      setError("");
      setActiveId((cur) => selectId ?? (list.some((s) => s.id === cur) ? cur : list[0]?.id ?? null));
      setChecked((cur) => cur.filter((id) => list.some((s) => s.id === id)));
      if (firstLoad.current) { firstLoad.current = false; setTab(list.length ? "signal" : "data"); }
      return list;
    } catch (e) { setError(e.message); return []; }
  }, []);

  const loadMeta = useCallback(() => api.get("/ml/classifiers").then(setMeta).catch(() => {}), []);
  useEffect(() => { refresh(); loadMeta(); }, [refresh, loadMeta]);

  const anyLive = sessions.some((s) => !s.ended_at);
  useEffect(() => {
    if (!anyLive) return;
    const t = setInterval(() => refresh(), 5000);
    return () => clearInterval(t);
  }, [anyLive, refresh]);

  const active = sessions.find((s) => s.id === activeId) || null;

  async function onCreated(id) {
    await refresh(id);
    setChecked((c) => (c.includes(id) ? c : [...c, id]));
  }

  async function remove(s) {
    if (!window.confirm(`Delete session #${s.id} (${s.subject_id}) and all its data?`)) return;
    try { await api.del(`/sessions/${s.id}`); await refresh(); } catch (e) { setError(e.message); }
  }

  function applyKey(e) {
    e.preventDefault();
    setKey(keyDraft);
    refresh();
    loadMeta();
  }

  const needSession = (view) => (active ? view : (
    <section className="panel"><div className="empty">Pick a session in the sidebar, or add data first.</div></section>
  ));

  return (
    <div className="app">
      <header className="topbar">
        <h1>EEG Workbench</h1>
        <form onSubmit={applyKey} className="keyform">
          <label>API key
            <input type="password" autoComplete="off" value={keyDraft} placeholder="if applicable"
                   onChange={(e) => setKeyDraft(e.target.value)} />
          </label>
          <button className="btn small">Apply</button>
        </form>
      </header>

      <div className="layout">
        <aside className="sidebar" aria-label="Recordings">
          <div className="side-head">
            <h2>Recordings</h2>
            <button className="btn small" onClick={() => refresh()}>Refresh</button>
          </div>
          {sessions.length === 0 && <p className="muted pad">None yet.</p>}
          <ul className="sessions">
            {sessions.map((s) => (
              <li key={s.id} className={s.id === activeId ? "active" : ""}>
                <input type="checkbox" checked={checked.includes(s.id)}
                       aria-label={`Include recording ${s.id} in analysis`}
                       onChange={() => setChecked((c) => (c.includes(s.id) ? c.filter((x) => x !== s.id) : [...c, s.id]))} />
                <button className="srow" onClick={() => setActiveId(s.id)}>
                  <span className="title">#{s.id} {s.subject_id}{!s.ended_at && <em className="live">live</em>}</span>
                  <span className="meta">{s.source}</span>
                  <span className="meta">{s.n_channels} ch, {s.sample_rate} Hz, {fmtTime(s.duration_s)}</span>
                </button>
                <button className="x" onClick={() => remove(s)} aria-label={`Delete recording ${s.id}`}>×</button>
              </li>
            ))}
          </ul>
          <p className="hint pad">Click a recording to view it. Tick the ones to train on or compare.</p>
        </aside>

        <main className="main">
          {error && <p className="notice error">{error}</p>}
          <nav className="tabs" role="tablist">
            {TABS.map(([k, label]) => (
              <button key={k} role="tab" aria-selected={tab === k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>{label}</button>
            ))}
          </nav>
          {tab === "signal" && needSession(active && <SignalView key={active.id} session={active} />)}
          {tab === "workload" && needSession(active && (
            <WorkloadView session={active} checkedIds={checked} classifiers={meta.classifiers} preferred={preferred} />))}
          {tab === "classify" && (
            <ClassifierView checkedIds={checked} classifiers={meta.classifiers} featureSets={meta.feature_sets}
                            onUse={(c) => { setPreferred({ ...c, at: Date.now() }); setTab("workload"); }} />)}
          {tab === "data" && <DataView onCreated={onCreated} hasSessions={sessions.length > 0} />}
        </main>
      </div>
    </div>
  );
}
