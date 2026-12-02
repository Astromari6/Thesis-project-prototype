import { useEffect, useRef, useState } from "react";

// Diverging scale for workload: teal (low) -> sand -> persimmon (high).
const STOPS = [[42, 140, 130], [233, 226, 212], [226, 81, 43]];
export function scaleColor(s) {
  const v = Math.min(1, Math.max(0, s)) * 2;
  const i = Math.min(1, Math.floor(v)), f = v - i;
  const a = STOPS[i], b = STOPS[i + 1];
  return `rgb(${a.map((c, k) => Math.round(c + (b[k] - c) * f)).join(",")})`;
}

export function niceStep(span, target = 8) {
  for (const s of [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600])
    if (span / s <= target) return s;
  return 7200;
}

export const fmtTime = (t) =>
  t >= 3600 ? `${Math.floor(t / 3600)}h${String(Math.floor((t % 3600) / 60)).padStart(2, "0")}`
  : t >= 60 ? `${Math.floor(t / 60)}:${String(Math.round(t % 60)).padStart(2, "0")}`
  : `${+t.toFixed(1)}s`;

const eventClass = (label) => (label === "rest" ? "ev-rest" : label === "load" ? "ev-load" : "ev-other");

/** Score (0-100) over time, with event shading and a heat ribbon that shares the time axis. */
export function TimeChart({ points, events = [], onHover, hover, height = 270 }) {
  const wrap = useRef(null);
  const [w, setW] = useState(720);
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(Math.max(280, e.contentRect.width)));
    ro.observe(wrap.current);
    return () => ro.disconnect();
  }, []);

  const m = { l: 40, r: 12, t: 16, b: 24 }, ribbon = 14, gap = 8;
  const plotH = height - m.t - m.b - ribbon - gap;
  const pw = w - m.l - m.r;
  const t0 = points.length ? points[0].t : 0;
  const t1 = points.length ? points[points.length - 1].t : 1;
  const x = (t) => m.l + ((t - t0) / (t1 - t0 || 1)) * pw;
  const y = (s) => m.t + plotH * (1 - s / 100);

  let d = "", pen = false;
  for (const p of points) {
    if (p.score == null) { pen = false; continue; }
    d += `${pen ? "L" : "M"}${x(p.t).toFixed(1)},${y(p.score).toFixed(1)}`;
    pen = true;
  }

  // ribbon: average the scores into at most one cell per 3 px
  const cells = [];
  const nb = Math.max(1, Math.min(points.length, Math.floor(pw / 3)));
  for (let b = 0; b < nb; b++) {
    const lo = Math.floor((b * points.length) / nb), hi = Math.max(lo + 1, Math.floor(((b + 1) * points.length) / nb));
    let sum = 0, n = 0;
    for (let i = lo; i < hi; i++) if (points[i].score != null) { sum += points[i].score; n++; }
    cells.push(n ? scaleColor(sum / n / 100) : null);
  }

  const step = niceStep(t1 - t0);
  const ticks = [];
  for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) ticks.push(t);

  const move = (e) => {
    if (!points.length || !onHover) return;
    const box = e.currentTarget.getBoundingClientRect();
    const t = t0 + ((e.clientX - box.left - m.l) / pw) * (t1 - t0);
    let lo = 0, hi = points.length - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (points[mid].t < t) lo = mid + 1; else hi = mid; }
    if (lo > 0 && Math.abs(points[lo - 1].t - t) < Math.abs(points[lo].t - t)) lo--;
    onHover(points[lo]);
  };

  return (
    <div ref={wrap} className="chart">
      <svg width={w} height={height} onMouseMove={move} onMouseLeave={() => onHover && onHover(null)}
           role="img" aria-label="Workload score over time">
        {events.filter((e) => e.duration_samples > 0 && e.t_end > t0 && e.t_start < t1).map((e, i) => (
          <g key={i}>
            <rect className={eventClass(e.label)} x={x(Math.max(t0, e.t_start))} y={m.t}
                  width={Math.max(0, x(Math.min(t1, e.t_end)) - x(Math.max(t0, e.t_start)))} height={plotH} />
            <text className="ev-label" x={x(Math.max(t0, e.t_start)) + 4} y={m.t + 11}>{e.label}</text>
          </g>
        ))}
        {[0, 35, 70, 100].map((v) => (
          <g key={v}>
            <line className={v === 70 ? "thr" : "grid"} x1={m.l} x2={m.l + pw} y1={y(v)} y2={y(v)} />
            <text className="tick" x={m.l - 6} y={y(v) + 4} textAnchor="end">{v}</text>
          </g>
        ))}
        {ticks.map((t) => (
          <text key={t} className="tick" x={x(t)} y={height - 6} textAnchor="middle">{fmtTime(t)}</text>
        ))}
        <path className="line" d={d} />
        {cells.map((c, i) => c && (
          <rect key={i} x={m.l + (i * pw) / nb} y={m.t + plotH + gap} width={pw / nb + 0.6} height={ribbon} fill={c} />
        ))}
        {hover && (
          <g>
            <line className="cross" x1={x(hover.t)} x2={x(hover.t)} y1={m.t} y2={m.t + plotH + gap + ribbon} />
            {hover.score != null && <circle className="dot" cx={x(hover.t)} cy={y(hover.score)} r="4" />}
          </g>
        )}
      </svg>
    </div>
  );
}
