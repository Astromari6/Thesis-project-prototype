# EEG Workbench

A runnable app that takes in EEG from **public datasets** or a **live device**, shows it,
estimates **cognitive workload** over time, and lets you **switch between machine-learning
classifiers and compare them**.

- **Backend:** Python, FastAPI, SQLite (`app/`)
- **Frontend:** React (`frontend/`). A ready-built copy is included in `frontend/dist`, so you
  do **not** need Node.js just to run it.

Commands are for **Windows PowerShell**. On Mac/Linux use `source .venv/bin/activate` instead
of `.venv\Scripts\Activate.ps1`.

---

## Run it (5 steps)

**1. Open PowerShell in this folder** (the one that contains `app/`, `frontend/`, `scripts/`).

```powershell
cd path\to\eeg_workbench
```

**2. Create and activate a virtual environment** (once).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the script: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then try again.

**3. Install the dependencies** (once; includes scikit-learn, SciPy and MNE, so allow a few minutes).

```powershell
pip install -r requirements.txt
```

**4. Start the server.** Leave this window open.

```powershell
uvicorn app.main:app
```

**5. Open the app:** http://127.0.0.1:8000

Click **Add data**, then **Generate demo** (twice, for two recordings). You now have something to explore.

---

## A 2-minute tour

| Tab | What to do |
|---|---|
| **Add data** | Generate a demo, import PhysioNet data, upload an EDF/BDF file, or start the simulated headset. |
| **Signal** | **Browse** a recording with Earlier / Later, or switch to **Live** to watch a recording that is still streaming. Shaded bands are labelled events (rest, load, T1...). |
| **Workload** | See a 0-100 workload score over time, with a heat ribbon under the chart. Hover the chart to read any moment. Switch method between the **Theta / alpha index** and a **Trained classifier**. **Compare datasets** puts ticked sessions side by side. |
| **Classifiers** | Tick sessions in the sidebar, choose classes, classifiers and features, then **Compare**. Click a classifier to see its confusion matrix. **Use for workload** sends it to the Workload tab. |

In the sidebar, **click** a recording to view it and **tick** the ones to analyse.

---

## Bringing in data

### Public data
- **PhysioNet motor imagery** (Add data tab): pick subject and run, press **Import**. Needs internet
  access from the server; the first download is a few MB. Events are T0 (rest), T1, T2.
  From the command line: `python -m scripts.import_edf --eegbci 1 4`
- **Your own EDF/BDF file** (Add data tab, or `python -m scripts.import_edf --path file.edf --subject S01`).
  Some datasets keep one condition per file (PhysioNet's mental-arithmetic set has a rest file and a
  task file per person). Give each file a **label** (`rest`, `arithmetic`) so the whole recording is
  tagged, then tick both sessions and run the classifiers.

### A live device
Hardware streams in through the same API every other source uses.

```powershell
# no hardware: the built-in simulated headset (or use the button in the app)
python -m scripts.simulate_device --seconds 60

# BrainFlow supports OpenBCI, Muse, g.tec and many other boards
pip install brainflow
python -m scripts.brainflow_adapter --seconds 30                                   # synthetic board
python -m scripts.brainflow_adapter --board-id 0 --serial-port COM3 --subject P01 --seconds 300   # OpenBCI Cyton
```

While streaming, open the **Signal** tab in **Live** mode. To use classifiers on your own recordings,
label what the person was doing (rest, task, ...) with events:

```powershell
$body = @{ sample_index = 2500; label = "task"; duration_samples = 5000 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/sessions/1/events -ContentType "application/json" -Body $body
```

---

## How the workload score works

For each sliding window (default 4 s, stepped every 1 s):

1. Estimate band power (delta, theta, alpha, beta, gamma) per channel (Welch).
2. **Index** = log10( theta power over frontal channels / alpha power over parietal channels ).
   Frontal theta tends to rise and parietal alpha to fall as mental effort increases.
3. **Score (0-100)** = the index, z-scored against a baseline (whole session or its first 30 s / 60 s /
   2 min) and passed through a logistic curve. 50 means "typical for this baseline".

**Trained classifier** mode instead trains on your labelled sessions (for example rest vs load) and
reports the probability of the class you call "high load" for every window of the current session.

Read the scores with care:
- They are **relative to a baseline within one recording**, so they compare moments, not people or headsets.
- They are a research proxy, **not** a medical or fitness-for-duty measure.
- If the current session is also in the training set, the app warns you: those scores are optimistic.
- The demo data is synthetic. It proves the pipeline works, not that the method works on real brains.

## How the classifier comparison works

1. Each labelled event is cut into non-overlapping epochs (1, 2 or 4 s).
2. Features per epoch: log band power, relative band power, or band ratios, for every channel.
3. Five classifiers: LDA, logistic regression, SVM (RBF), random forest, k-nearest neighbours.
4. Validation: **hold out whole events** (epochs from one event never sit on both sides of the split), or
   **leave one session out** to test generalisation to a new recording.
5. The chart shows accuracy against the **majority-class baseline** (dashed line). Look at the fold
   spread too: with few events, differences of a few points are noise.

---

## Optional settings

**API key.** Set it before starting the server; enter the same key in the app's top bar.

```powershell
$env:EEG_API_KEY = "a-long-random-string"
uvicorn app.main:app
```

Scripts read `EEG_API_KEY` from their own window too. Use HTTPS before using real subject data over a network.

**Database location** (default `data/eeg.db`): `$env:EEG_DB_PATH = "D:\eeg\eeg.db"`

**Changing the React app** (needs Node.js 20+):

```powershell
cd frontend
npm install
npm run dev        # hot-reloading dev server on http://localhost:5173 (keep uvicorn running too)
npm run build      # rebuilds frontend/dist, which uvicorn serves
```

**Tests:**

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Page says "EEG Workbench API is running... not built yet" | `frontend/dist` is missing. Rebuild it (see above) or re-extract the project. |
| `No module named 'app'` | Run commands from the project folder, not from inside `app/`. |
| Live mode never says "Live" | Install the server with `pip install "uvicorn[standard]"` (WebSocket support). `requirements.txt` already does this. |
| Red "401" message | The server has an API key. Enter it in the top bar and press **Apply**. |
| PhysioNet import fails | The server needs internet access. Download an EDF file yourself and use **Your own EDF file**. |
| Classifiers say "no labelled epochs" | The ticked sessions have no events. Label them (see "A live device"), or use demo / PhysioNet data. |
| "need at least 2 separate events" | Each class needs two or more events for cross-validation. Record more, or use a longer demo. |
| `Address already in use` | Another server is on port 8000. Use `uvicorn app.main:app --port 8001`. |

---

## Project layout

```
app/
  main.py         API routes, WebSocket, serves the React app
  service.py      all database logic
  db.py           tables and connections (SQLite, WAL mode)
  features.py     band power and feature sets
  workload.py     workload index and score
  ml.py           epoching, classifier comparison, classifier timelines
  importers.py    EDF/BDF, PhysioNet and demo-data import
  synth.py        synthetic rest/load EEG
  simulator.py    in-server simulated headset
  auth.py         optional API key
  streaming.py    live fan-out to browsers
frontend/
  src/            React source (App.jsx and components/)
  dist/           built app, served by uvicorn
scripts/          simulate_device.py, brainflow_adapter.py, import_edf.py
tests/            pytest suite
```

## API summary (full interactive docs at http://127.0.0.1:8000/docs)

| Method | Path | Purpose |
|---|---|---|
| POST / GET / DELETE | `/sessions`, `/sessions/{id}` | create, list, inspect, delete recordings |
| POST | `/sessions/{id}/chunks` | stream samples in: `{start_sample, samples: [[ch1..chN], ...]}` |
| GET | `/sessions/{id}/data` | read a window (`null` marks dropped samples) |
| POST / GET | `/sessions/{id}/events` | event labels |
| WS | `/ws/sessions/{id}` | live chunks |
| GET | `/sessions/{id}/workload` | workload timeline and per-label summary |
| GET | `/workload/compare?session_ids=1,2` | workload summary per session |
| GET | `/ml/classifiers`, `/ml/labels` | options and available event labels |
| POST | `/ml/compare` | cross-validated classifier comparison |
| POST | `/ml/timeline` | train on sessions, score another session over time |
| POST | `/demo/generate`, `/import/physionet`, `/import/edf` | data in |
| GET / POST | `/devices/simulator[/start\|/stop]` | simulated headset |
