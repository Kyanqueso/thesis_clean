# Indirect Prompt Injection Detection (Thesis)

Embeds `(user_intent, context)` pairs and classifies them as malicious or benign.
A local dashboard shows the results and lets you test the trained classifiers on your own text.

**You need:** Python 3.13 (on Windows, tick "Add python.exe to PATH"), Git, about 12 GB of disk space and 16 GB of RAM. No GPU is needed.

## Setup

**1. Clone the repo and install the packages** (takes 5–10 minutes):

```powershell
git clone https://github.com/Kyanqueso/thesis_clean.git
cd thesis_clean
py -3.13 -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS/Linux, use `python3.13 -m venv venv` and `venv/bin/python` instead of `venv\Scripts\python.exe`, here and in every command below.
Don't change the versions in `requirements.txt`: the saved models only load with those versions.

**2. Download the data, runs and models** from the team Drive: **[Drive link]**.
Extract all three zips **directly into `thesis_clean`**, so that you get `thesis_clean/data/` and `thesis_clean/runs/...`.
Windows "Extract All" adds an extra folder named after the zip by default, so change the destination.

**3. Check that everything was found:**

```powershell
venv\Scripts\python.exe -m app.doctor
```

You should see all 3 datasets marked `ok` and `runs with results: 9/9 · with predictions: 9/9 · with models: 9/9`.
If something is missing, its folder is almost always one level too deep.

**4. Start the dashboard** and open http://127.0.0.1:8756 (stop it with `Ctrl+C`):

```powershell
venv\Scripts\python.exe -m uvicorn app.server:app --port 8756
```

## Dashboard

| Tab | What it does |
|---|---|
| **Simulation** | Type a user intent and a context (or upload a file) to get a verdict and its risk score. It uses the Pipeline 3 models. |
| **Analysis** | Results for every pipeline, mode, embedding and classifier, plus training results, error analysis, ECE, statistical tests and resources. |
| **Run** | Retrains the classifiers. You don't normally need it, because all 135 models are already in the Drive copy. |
| **Files** | Lists the datasets and run outputs, and lets you look inside them. |

Embeddings in the Simulation tab:
- **minilm** runs locally. Its first request takes about 30 seconds.
- **openai** needs an API key. Add it with the ⚙ Settings button and click **Save and test**; no restart is needed.
- **qwen3** loads an 8 GB model, so it isn't practical on a laptop.

## Command line (optional)

| Command | What it does |
|---|---|
| `src\run_all_pipelines.py` | Embeds anything missing and retrains every run. Takes 5–8 hours; add `--force` to re-embed. |
| `src\post_run_analysis.py` | Writes the ECE, disk usage, duplicate scan and z-test tables. |
| `src\train_results.py` | Scores each classifier on its own training rows. |
| `src\error_analysis.py` | Writes the Pipeline 3 error analysis and the dimension experiment. |
| `src\end_to_end_latency.py` | Times embedding plus classification per prompt. Use `--embeddings minilm` on a laptop. |

Run each one as `venv\Scripts\python.exe <script>`. The tables go to `runs/analysis/`, and the dashboard reads them from there.
Retraining overwrites a run's `results/` and `figures/`. Accuracy stays the same because the seed is fixed, but timings become your machine's, so the thesis uses the Drive copy.
Don't start the server with `--reload` while something is training, because it would kill the job.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named ...` in a job log | Start the server with `venv\Scripts\python.exe` as in step 4. |
| Simulation says "No trained classifiers yet" | `models/` isn't inside the run folders. Run `app.doctor` and look for `M:15`. |
| Datasets missing even though you copied them | Fix the folder layout, then restart the server. |
| "address already in use" | A server is already running. Close it, or use `--port 8757`. |
| A model fails to load | Reinstall the packages from `requirements.txt`. |
