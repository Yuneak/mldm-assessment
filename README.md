# MLDM assessment workspace

All three notebooks live in the project root and use one shared Python 3.13 environment in `.venv`.

- `01_clustering.ipynb`: Customer Personality Analysis
- `02_classification.ipynb`: Online Shoppers Purchasing Intention (completed and executed)
- `03_text_mining.ipynb`: Sentiment Labelled Sentences (completed and executed)

## Datasets

Keep original source files within the appropriate task folder:

- `data/clustering/marketing_campaign.csv`
- `data/classification/`
- `data/text_mining/`

The clustering notebook starts with a Dataset Collection section. Its self-contained code downloads the public Kaggle ZIP and places `marketing_campaign.csv` in `data/clustering/` automatically. It reuses a validated local CSV on later runs, or restores it from the saved ZIP if the CSV is missing. The first download needs internet access to Kaggle; cached runs do not. No Kaggle package or API key was needed for this public download when tested.

Paths are resolved on the running system, with no hard-coded Windows user directory. When run as a standalone notebook without the project files, it uses the current working folder as its root. The selected Python environment still needs the packages in `requirements.txt`.

The classification notebook also collects its UCI dataset automatically into `data/classification/`. The sentiment notebook collects the three UCI sentence files into `data/text_mining/`. All three reuse checked local copies and can restore missing files from their saved ZIPs. Keep the original data unchanged and perform preprocessing in the notebooks.

## Shared environment

The virtual environment is local and is not stored in Git. After cloning, create it once and install dependencies from the project root.

On Windows with Python 3.13:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux with Python 3.13:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab
```

`requirements.txt` is the cross-platform dependency list. `requirements-lock.txt` records the original Windows installation and includes platform-specific packages; use it as a version record when reproducing on another operating system.

Open each notebook and select `.venv\Scripts\python.exe` as its kernel in VS Code. Alternatively, launch JupyterLab using:

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

All three notebooks are complete and executed, with embedded tables, simple explanations and figures. Results are saved under `outputs/clustering/`, `outputs/classification/` and `outputs/text_mining/`.

To rerun clustering with rich outputs in the shared environment:

```powershell
.\.venv\Scripts\python.exe scripts/run_notebook.py
```

The runner uses a local IPython session without launching a separate kernel process. `requirements-lock.txt` records installed package versions. `scripts/build_clustering_notebook.py` rebuilds the notebook source and clears its outputs; run the execution script afterwards. The recorded-results commentary must be reviewed if the dataset or modelling choices change.

For classification:

```powershell
.\.venv\Scripts\python.exe scripts/run_notebook.py 02_classification.ipynb
```

The classification runner fills the Markdown observations from that run's results. It compares logistic regression with random forest, chooses settings by training-only group-aware cross-validation, chooses thresholds on validation, and reports a separate final test. Identical main-feature patterns stay in the same split. PageValues is excluded from the main models and included only in a validation sensitivity check. The task analyses completed sessions retrospectively; it does not establish real-time deployment readiness.

`scripts/build_classification_notebook.py` rebuilds the notebook and clears execution outputs. Execute it afterwards with the command above to populate both outputs and result explanations.

For sentiment analysis:

```powershell
.\.venv\Scripts\python.exe scripts/run_notebook.py 03_text_mining.ipynb
```

The sentiment notebook uses TF-IDF and logistic regression, training-only group-aware cross-validation, and a separate 600-sentence test. It includes positive/negative word clouds, per-domain evaluation, an exploratory unseen-domain comparison and error analysis. Identical cleaned texts stay in the same split. The parser preserves the two IMDb sentences that span multiple physical lines. The balanced positive/negative sample does not represent natural customer satisfaction rates and excludes neutral sentiment.

`scripts/build_text_notebook.py` rebuilds the sentiment notebook and clears outputs; the execution command above repopulates both results and the Markdown observations.

## Report and repository contents

`report/report.md` contains the report manuscript, and `report/00836807.pdf` contains the checked PDF export. `report/assets/` includes the figures, comparison-table images and screenshots of selected executed code/output used in the report. Optional report-rendering helpers are also retained; they are separate from running the three analysis notebooks.

The repository includes the original datasets, executed notebooks, analysis scripts, dependency files, result tables, charts and report. Virtual environments, credentials, notebook caches and temporary report QA files are excluded. Dataset sources and attribution are documented in each task's data folder; their original licences continue to apply.

This assessment project and its report include a student ID and individual-level source-record references. Keep the repository private unless the contents have been reviewed for public sharing.
