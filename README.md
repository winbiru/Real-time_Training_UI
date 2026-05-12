# AI Training Dashboard + LLM Metrics

A modern, interactive Streamlit dashboard for:
- Training classical ML models with real-time progress visualization
- Monitoring system resources (CPU, RAM, GPU)
- Tracking saved model artifacts
- Previewing production-style LLM metrics (Claude / GPT-Codex style)

This project is designed as a practical foundation you can evolve into a reusable internal library.

## Why This Project

Most training demos only show final accuracy.
This dashboard focuses on the full lifecycle:
- Configure
- Train with live feedback
- Evaluate deeply
- Track artifacts
- Observe LLM serving KPIs in one place

It is ideal for demos, workshops, internal PoCs, and building a lightweight MLOps UI.

## Feature Highlights

### 1) Real-Time ML Training
- Incremental training loop with progress bar
- Live line chart for:
  - Train Accuracy
  - Validation Accuracy
- Step-by-step status (sample count + validation score)

### 2) Rich Evaluation
- Confusion matrix heatmap
- Classification report (JSON view)
- ROC curve (for binary classification when `predict_proba` is available)
- Sample predictions table

### 3) System Monitoring
- CPU usage
- Memory usage
- GPU count
- Optional GPU detail panel:
  - Load
  - Used/Free VRAM
  - Temperature

### 4) Saved Models Sidebar Panel
- Timestamped model persistence to avoid overwrite
- Right-side list of latest saved models
- Immediate refresh after each training run

### 5) LLM Metrics Dashboard (Preview Mode)
A dedicated tab inspired by real LLM ops metrics:
- Provider
- Context window
- Max output tokens
- Tool calling / multimodal capability
- Latency
- TTFT (Time To First Token)
- Tokens/sec
- Cost/request
- Input/Output/Total tokens
- Success and error rates
- Trend charts over time

> Note: Current LLM metrics are simulated for UI preview. You can replace with real provider API telemetry.

## Project Structure

```
python/
  plugin_demo.py        # Main Streamlit app
  saved_models/         # Saved model artifacts (.pkl)
  trained_model.pkl     # Legacy single-model artifact (can be removed)
  README.md
```

## Tech Stack

- Python 3.12+
- Streamlit
- scikit-learn
- pandas, numpy
- matplotlib, seaborn
- psutil
- GPUtil

## Installation

### 1) Create and activate virtual environment

PowerShell:

```powershell
cd d:\python
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```powershell
pip install streamlit scikit-learn pandas numpy matplotlib seaborn psutil GPUtil setuptools
```

## Run the App

```powershell
streamlit run d:\python\plugin_demo.py
```

Open the local URL shown by Streamlit (usually `http://localhost:8501`).

## How To Use

1. Select language and configuration in the sidebar.
2. Choose dataset:
- Iris
- Wine
- Breast Cancer
- Upload CSV (last column is treated as target)
3. Select model and hyperparameters.
4. Observe real-time training chart.
5. Review evaluation tabs.
6. Check saved models list on the right panel.
7. Inspect the LLM Metrics tab for serving KPI preview.

## CSV Dataset Requirements

- Last column = target label
- Numeric features recommended
- If text/categorical columns exist, they are label-encoded automatically

## Turning This Into a Reusable Library

Recommended refactor path:

1. Split modules:
- `ui/` for Streamlit pages/components
- `ml/` for model training/evaluation utilities
- `llm/` for provider integrations and telemetry parsing
- `core/` for shared configs and schemas
2. Add a `pyproject.toml`
3. Add unit tests for:
- data loading
- model builder
- training history generation
- model save/list functions
4. Publish internal package to your artifact registry

## Suggested Next Enhancements

- Add Start/Stop controls for live training
- Add delete/load actions for saved models
- Add real OpenAI / Anthropic / Azure OpenAI metric adapters
- Add experiment tracking (MLflow / Weights & Biases)
- Add authentication and role-based access for team usage

## Troubleshooting

### `ModuleNotFoundError: distutils`
If a dependency still references `distutils` under Python 3.12, patch it to use `shutil.which` or upgrade to a compatible package version.

### GPU not detected
- Ensure NVIDIA driver is installed
- Ensure `nvidia-smi` works in terminal
- If no GPU is present, app gracefully falls back to CPU-only display

### Streamlit port issue
Run with a custom port:

```powershell
streamlit run d:\python\plugin_demo.py --server.port 8502
```

## Performance Notes

- Real-time training simulation retrains per step; good for visualization, not for fastest training.
- For large datasets, consider reducing chart steps or switching to partial-fit compatible models.

## License

Use internally or add your preferred OSS license file (`LICENSE`) before public release.

## Acknowledgment

Built as an interactive AI training + LLM observability demo focused on clarity, speed, and extensibility.
