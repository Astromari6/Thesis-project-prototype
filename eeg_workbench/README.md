# EEG Workbench

EEG Workbench loads brain-signal (EEG) recordings from public datasets or a live headset, shows them in your browser, and estimates mental workload over time. It can also train several machine-learning classifiers on labelled recordings and compare how well each one performs.

## How to start it (Windows)

**1. Install Python** from https://www.python.org/downloads/ (tick **"Add python.exe to PATH"**), then open a new PowerShell window.

**2. Open PowerShell in this folder.**

```powershell
cd path\to\eeg_workbench
```

**3. Run these commands** (the first four are only needed once).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app
```

**4. Open http://127.0.0.1:8000 in your browser.**

Click **Add data**, then **Generate demo** to try it with sample data.

## Next time

```powershell
cd path\to\eeg_workbench
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app
```

Press `Ctrl+C` in the PowerShell window to stop the server.

For data import, live devices, and troubleshooting, see `README.md`.
