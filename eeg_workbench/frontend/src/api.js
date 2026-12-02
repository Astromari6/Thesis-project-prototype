// Tiny fetch wrapper. The API key (if the server has one) is kept for this browser tab only.
let apiKey = sessionStorage.getItem("eeg_api_key") || "";

export const getKey = () => apiKey;
export const setKey = (k) => {
  apiKey = k.trim();
  sessionStorage.setItem("eeg_api_key", apiKey);
};

function explain(detail) {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail))   // FastAPI validation errors
    return detail.map((d) => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join("; ");
  return JSON.stringify(detail);
}

async function request(method, path, body) {
  const headers = apiKey ? { "X-API-Key": apiKey } : {};
  let payload;
  if (body instanceof FormData) payload = body;
  else if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(body);
  }
  const r = await fetch(path, { method, headers, body: payload });
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = explain((await r.json()).detail); } catch (_) { /* not JSON */ }
    throw new Error(`${r.status}: ${msg}`);
  }
  return r.status === 204 ? null : r.json();
}

export const api = {
  get: (p) => request("GET", p),
  post: (p, b) => request("POST", p, b ?? {}),
  del: (p) => request("DELETE", p),
};

export function wsUrl(path) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const q = apiKey ? `?api_key=${encodeURIComponent(apiKey)}` : "";
  return `${proto}://${location.host}${path}${q}`;
}
