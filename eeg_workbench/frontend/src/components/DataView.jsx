import { useEffect, useState } from "react";
import { api } from "../api";

const RUNS = [
  "Baseline, eyes open", "Baseline, eyes closed",
  "Open and close left or right fist", "Imagine left or right fist",
  "Open and close both fists or both feet", "Imagine both fists or both feet",
];
const runLabel = (r) => `Run ${r}: ${RUNS[r <= 2 ? r - 1 : 2 + ((r - 3) % 4)]}`;

function Card({ title, children }) {
  return <section className="card"><h3>{title}</h3>{children}</section>;
}

export default function DataView({ onCreated, hasSessions }) {
  const [busy, setBusy] = useState("");
  const [err, setErr] = useState("");
  const [msg, setMsg] = useState("");
  const [minutes, setMinutes] = useState(3);
  const [block, setBlock] = useState(20);
  const [subject, setSubject] = useState(1);
  const [run, setRun] = useState(4);
  const [file, setFile] = useState(null);
  const [upSubject, setUpSubject] = useState("S01");
  const [upLabel, setUpLabel] = useState("");
  const [simSeconds, setSimSeconds] = useState(120);
  const [sim, setSim] = useState({ running: false, session_id: null });

  const pollSim = () => api.get("/devices/simulator").then(setSim).catch(() => {});
  useEffect(() => { pollSim(); }, []);
  useEffect(() => {
    if (!sim.running) return;
    const t = setInterval(pollSim, 2000);
    return () => clearInterval(t);
  }, [sim.running]);

  async function act(name, fn, done) {
    setBusy(name); setErr(""); setMsg("");
    try { const s = await fn(); if (s) { setMsg(done(s)); await onCreated(s.id ?? s.session_id); } }
    catch (e) { setErr(e.message); }
    finally { setBusy(""); }
  }

  const upload = () => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("subject_id", upSubject || "unknown");
    if (upLabel.trim()) fd.append("label", upLabel.trim());
    return act("upload", () => api.post("/import/edf", fd),
      (s) => `Imported session #${s.id}: ${s.n_channels} channels, ${Math.round(s.duration_s)} s.`);
  };

  return (
    <section className="panel data-grid">
      {!hasSessions && (
        <p className="lead">No recordings found. But don't worry, you can still generate dummy data to use.
          Then try the Workload and Classifiers tabs.</p>
      )}
      {err && <p className="notice error">{err}</p>}
      {msg && <p className="notice ok">{msg}</p>}

      <Card title="Demo dataset">
        <p className="hint">Simple synthetic EEG that alternates between a relaxed state and a loaded state
          , with matching events. It only exercises the pipeline and is not real data.</p>
        <div className="row">
          <label className="field">Length (min)<input type="number" min="0.5" max="30" step="0.5" value={minutes} onChange={(e) => setMinutes(+e.target.value)} /></label>
          <label className="field">Block (s)<input type="number" min="2" max="120" value={block} onChange={(e) => setBlock(+e.target.value)} /></label>
          <button className="btn primary" disabled={!!busy}
            onClick={() => act("demo", () => api.post("/demo/generate", { minutes, block_s: block }), (s) => `Created demo session #${s.id}.`)}>
            {busy === "demo" ? "Generating…" : "Generate demo"}
          </button>
        </div>
      </Card>

      <Card title="Public data: PhysioNet motor imagery">
        <p className="hint">Work in progress, but should retrieve data from the PhysioNet database if internet is provided.</p>
        <div className="row">
          <label className="field">Subject (1–109)<input type="number" min="1" max="109" value={subject} onChange={(e) => setSubject(+e.target.value)} /></label>
          <label className="field">Run
            <select value={run} onChange={(e) => setRun(+e.target.value)}>
              {Array.from({ length: 14 }, (_, i) => i + 1).map((r) => <option key={r} value={r}>{runLabel(r)}</option>)}
            </select>
          </label>
          <button className="btn primary" disabled={!!busy}
            onClick={() => act("pn", () => api.post("/import/physionet", { subject, run }), (s) => `Imported subject ${subject}, run ${run} as session #${s.id}.`)}>
            {busy === "pn" ? "Downloading…" : "Import"}
          </button>
        </div>
      </Card>

      <Card title="Your own EDF / BDF file">
        <p className="hint">Any recording from a public dataset or  lab. If a dataset keeps one condition per file
          enter a label such as 
          rest or arithmetic to mark the whole recording, then tick both sessions in the sidebar to classify them.</p>
        <div className="row">
          <label className="field">File<input type="file" accept=".edf,.bdf" onChange={(e) => setFile(e.target.files[0] || null)} /></label>
          <label className="field">Subject ID<input value={upSubject} onChange={(e) => setUpSubject(e.target.value)} /></label>
          <label className="field">Label (optional)<input value={upLabel} onChange={(e) => setUpLabel(e.target.value)} placeholder="rest" /></label>
          <button className="btn primary" disabled={!!busy || !file} onClick={upload}>
            {busy === "upload" ? "Importing…" : "Upload"}
          </button>
        </div>
      </Card>

      <Card title="Live device">
        <p className="hint">Work in progress, but it will connect to input device and recieve signals through it.</p>
        <div className="row">
          <label className="field">Run for (s)<input type="number" min="5" max="3600" value={simSeconds} onChange={(e) => setSimSeconds(+e.target.value)} /></label>
          {!sim.running ? (
            <button className="btn primary" disabled={!!busy}
              onClick={() => act("sim", async () => { await api.post("/devices/simulator/start", { seconds: simSeconds, block_s: 20 }); const s = await api.get("/devices/simulator"); setSim(s); return s; },
                (s) => `Simulated headset streaming into session #${s.session_id}.`)}>
              Start simulated headset
            </button>
          ) : (
            <button className="btn" onClick={() => api.post("/devices/simulator/stop").then(setSim)}>Stop (session #{sim.session_id})</button>
          )}
        </div>
        <pre className="code">{`# real board (OpenBCI Cyton on COM3)
python -m scripts.brainflow_adapter --board-id 0 --serial-port COM3 --subject P01 --seconds 300

# BrainFlow's synthetic board, no hardware
python -m scripts.brainflow_adapter --seconds 30`}</pre>
        <p className="hint">Label what the person is doing while they record (POST /sessions/&#123;id&#125;/events). The classifiers
          and the labelled-segment workload summary both need those labels.</p>
      </Card>
    </section>
  );
}
