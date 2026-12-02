"""Pretend to be an EEG headset: create a session, then POST ~0.25 s chunks in real time.

A real device adapter later does exactly this, with real samples instead of sin + noise.
"""
import argparse
import os
import time

import numpy as np
import requests


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--seconds", type=float, default=10)
    p.add_argument("--rate", type=float, default=250)
    args = p.parse_args()

    http = requests.Session()
    if os.environ.get("EEG_API_KEY"):
        http.headers["X-API-Key"] = os.environ["EEG_API_KEY"]

    names = ["Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2"]
    r = http.post(f"{args.url}/sessions", json={
        "subject_id": "SIM001", "sample_rate": args.rate, "channel_names": names,
        "source": "simulator", "device": "sim-8ch", "units": "uV"})
    r.raise_for_status()
    sid = r.json()["id"]
    print("session", sid)

    chunk_n = int(args.rate / 4)
    rng = np.random.default_rng()
    start = 0
    t0 = time.time()
    while start < args.seconds * args.rate:
        t = (start + np.arange(chunk_n)) / args.rate
        alpha = 20 * np.sin(2 * np.pi * 10 * t)[:, None]          # 10 Hz "alpha"
        samples = alpha + rng.normal(0, 5, (chunk_n, len(names)))
        resp = http.post(f"{args.url}/sessions/{sid}/chunks",
                             json={"start_sample": start, "samples": samples.tolist()})
        resp.raise_for_status()
        if start == 0:
            http.post(f"{args.url}/sessions/{sid}/events",
                          json={"sample_index": 0, "label": "recording_start"})
        start += chunk_n
        time.sleep(max(0, t0 + start / args.rate - time.time()))   # stay real-time
    http.post(f"{args.url}/sessions/{sid}/end")
    print("done")


if __name__ == "__main__":
    main()
