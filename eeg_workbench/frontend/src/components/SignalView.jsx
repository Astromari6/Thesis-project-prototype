import { useCallback, useEffect, useRef, useState } from "react";
import { api, wsUrl } from "../api";
import { fmtTime, niceStep } from "./charts.jsx";

const cssVar = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

function drawSignal(canvas, s) {
  const ctx = canvas && canvas.getContext("2d");
  if (!ctx) return;
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  ctx.font = "11px system-ui, sans-serif";

  const { session, rows, start, events } = s;
  if (!session || !rows.length) {
    ctx.fillStyle = cssVar("--muted");
    ctx.fillText("No samples in this window yet", 16, 24);
    return;
  }
  const left = 64, right = 10, top = 18, bottom = 22;
  const pw = W - left - right, ph = H - top - bottom;
  const C = session.n_channels, lane = ph / C, n = rows.length, sr = session.sample_rate;
  const t0 = start / sr, dur = n / sr;
  const xOf = (i) => left + (i / n) * pw;

  const stepT = niceStep(dur, 10);
  ctx.strokeStyle = cssVar("--rule"); ctx.fillStyle = cssVar("--muted"); ctx.lineWidth = 1;
  ctx.textAlign = "center";
  for (let t = Math.ceil(t0 / stepT) * stepT; t <= t0 + dur; t += stepT) {
    const x = left + ((t - t0) / dur) * pw;
    ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + ph); ctx.stroke();
    ctx.fillText(fmtTime(t), x, H - 6);
  }

  ctx.textAlign = "left";
  for (const e of events) {
    const i = e.sample_index - start;
    const iEnd = i + e.duration_samples;
    if (iEnd < 0 || i > n) continue;
    const col = e.label === "load" ? cssVar("--load") : e.label === "rest" ? cssVar("--rest") : cssVar("--ink");
    if (e.duration_samples > 0) {
      ctx.globalAlpha = 0.08; ctx.fillStyle = col;
      const a = xOf(Math.max(0, i)), b = xOf(Math.min(n, iEnd));
      ctx.fillRect(a, top, b - a, ph);
      ctx.globalAlpha = 1;
    }
    if (i >= 0 && i <= n) {
      ctx.strokeStyle = col; ctx.fillStyle = col; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(xOf(i), top); ctx.lineTo(xOf(i), top + ph); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillText(e.label, xOf(i) + 3, top - 5);
    }
  }

  for (let c = 0; c < C; c++) {
    const yMid = top + lane * (c + 0.5);
    let mn = Infinity, mx = -Infinity;
    for (let i = 0; i < n; i++) {
      const v = rows[i][c];
      if (v === null) continue;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    ctx.strokeStyle = cssVar("--rule");
    ctx.beginPath(); ctx.moveTo(left, top + lane * (c + 1)); ctx.lineTo(left + pw, top + lane * (c + 1)); ctx.stroke();
    ctx.fillStyle = cssVar("--ink"); ctx.textAlign = "right";
    ctx.fillText(session.channel_names[c], left - 8, yMid + 4);
    if (mn === Infinity) continue;
    ctx.fillStyle = cssVar("--muted");
    ctx.fillText(`±${((mx - mn) / 2).toFixed(0)} ${session.units}`, left - 8, yMid + 16);

    const mid = (mn + mx) / 2, half = Math.max((mx - mn) / 2, 1e-9);
    const yOf = (v) => yMid - ((v - mid) / half) * lane * 0.45;
    ctx.strokeStyle = cssVar("--signal"); ctx.lineWidth = 1;
    ctx.beginPath();
    let pen = false;
    if (n > pw * 2) {                       // many samples per pixel: min/max envelope
      for (let px = 0; px < pw; px++) {
        const i0 = Math.floor((px * n) / pw), i1 = Math.max(i0 + 1, Math.floor(((px + 1) * n) / pw));
        let lo = Infinity, hi = -Infinity;
        for (let i = i0; i < i1; i++) {
          const v = rows[i][c];
          if (v === null) continue;
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
        if (lo === Infinity) { pen = false; continue; }
        const x = left + px;
        if (!pen) { ctx.moveTo(x, yOf(lo)); pen = true; } else ctx.lineTo(x, yOf(lo));
        ctx.lineTo(x, yOf(hi));
      }
    } else {
      for (let i = 0; i < n; i++) {
        const v = rows[i][c];
        if (v === null) { pen = false; continue; }
        if (!pen) { ctx.moveTo(xOf(i), yOf(v)); pen = true; } else ctx.lineTo(xOf(i), yOf(v));
      }
    }
    ctx.stroke();
  }
}

// Add a live chunk to the rolling window. Dropped samples become null rows (a visible break).
function appendLive(s, startSample, samples, win) {
  if (!s.rows.length) { s.start = startSample; s.rows = samples.slice(); }
  else {
    const end = s.start + s.rows.length;
    if (startSample < end) return;
    if (startSample - end >= win) { s.rows = samples.slice(); s.start = startSample; }
    else {
      const blank = new Array(s.session.n_channels).fill(null);
      for (let i = 0; i < startSample - end; i++) s.rows.push(blank);
      for (const r of samples) s.rows.push(r);
    }
  }
  if (s.rows.length > win) {
    const drop = s.rows.length - win;
    s.rows = s.rows.slice(drop);
    s.start += drop;
  }
}

export default function SignalView({ session }) {
  const canvasRef = useRef(null);
  const st = useRef({ session, rows: [], start: 0, events: [] });
  const [mode, setMode] = useState(session.ended_at ? "browse" : "live");
  const [winS, setWinS] = useState(10);
  const [status, setStatus] = useState("");
  const [err, setErr] = useState("");

  useEffect(() => { st.current.session = session; });

  const schedule = useCallback(() => {
    requestAnimationFrame(() => drawSignal(canvasRef.current, st.current));
  }, []);

  const loadWindow = useCallback(async () => {
    const s = st.current;
    const n = Math.max(1, Math.round(winS * session.sample_rate));
    const d = await api.get(`/sessions/${session.id}/data?start_sample=${s.start}&n_samples=${n}`);
    s.rows = d.samples;
    s.start = d.start_sample;
    const sr = session.sample_rate;
    setStatus(`${fmtTime(s.start / sr)} – ${fmtTime((s.start + s.rows.length) / sr)}`);
    schedule();
  }, [session.id, session.sample_rate, winS, schedule]);

  useEffect(() => {
    let off = false, ws = null, timer = null;
    const s = st.current;
    s.rows = []; s.start = 0; s.events = [];
    setErr("");
    (async () => {
      try {
        const meta = await api.get(`/sessions/${session.id}`);
        s.events = await api.get(`/sessions/${session.id}/events`);
        if (off) return;
        const win = Math.max(1, Math.round(winS * meta.sample_rate));
        if (mode === "live") s.start = Math.max(0, meta.n_samples - win);
        await loadWindow();
        if (off || mode !== "live") return;
        ws = new WebSocket(wsUrl(`/ws/sessions/${session.id}`));
        ws.onopen = () => setStatus("Live");
        ws.onclose = () => { if (!off) setStatus("Live stream ended"); };
        ws.onmessage = (ev) => {
          const m = JSON.parse(ev.data);
          appendLive(s, m.start_sample, m.samples, win);
          schedule();
        };
        timer = setInterval(async () => {
          try { s.events = await api.get(`/sessions/${session.id}/events`); } catch (_) { /* keep old */ }
        }, 3000);
      } catch (e) { if (!off) setErr(e.message); }
    })();
    return () => {
      off = true;
      if (ws) { ws.onclose = null; ws.close(); }
      clearInterval(timer);
    };
  }, [session.id, mode, winS, loadWindow, schedule]);

  useEffect(() => {
    const el = canvasRef.current;
    const ro = new ResizeObserver(schedule);
    ro.observe(el);
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    mq.addEventListener("change", schedule);
    return () => { ro.disconnect(); mq.removeEventListener("change", schedule); };
  }, [schedule]);

  const step = async (dir) => {
    const s = st.current;
    try {
      const meta = await api.get(`/sessions/${session.id}`);
      const w = Math.round(winS * meta.sample_rate);
      s.start = Math.max(0, Math.min(s.start + dir * w, Math.max(0, meta.n_samples - w)));
      await loadWindow();
    } catch (e) { setErr(e.message); }
  };

  return (
    <section className="panel">
      <div className="toolbar">
        <div className="seg" role="group" aria-label="Mode">
          <button className={mode === "browse" ? "on" : ""} onClick={() => setMode("browse")}>Browse</button>
          <button className={mode === "live" ? "on" : ""} onClick={() => setMode("live")}>Live</button>
        </div>
        <label className="inline">Window
          <select value={winS} onChange={(e) => setWinS(+e.target.value)}>
            {[2, 5, 10, 20, 30, 60].map((v) => <option key={v} value={v}>{v} s</option>)}
          </select>
        </label>
        {mode === "browse" && (
          <>
            <button className="btn" onClick={() => step(-1)}>Earlier</button>
            <button className="btn" onClick={() => step(1)}>Later</button>
          </>
        )}
        <span className="status">{status}</span>
      </div>
      {err && <p className="notice error">{err}</p>}
      <div className="canvas-wrap"><canvas ref={canvasRef} /></div>
      <p className="hint">Each channel is scaled to its own range in the window. Shaded bands are labelled events.
        Gaps from dropped samples show as breaks in the trace.</p>
    </section>
  );
}
