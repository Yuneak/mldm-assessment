# MLDM assessment workspace

All three notebooks live in the project root and use one shared Python 3.13 environment in `.venv`.

- `01_clustering.ipynb`: Customer Personality Analysis
- `02_classification.ipynb`: Online Shoppers Purchasing Intention
- `03_text_mining.ipynb`: Sentiment Labelled Sentences

## Datasets

Each notebook first tries to download its original public ZIP from Kaggle or UCI. It reads the expected data files from the downloaded archive in memory and checks their SHA-256 hashes against the analysed version. If the download fails or validation fails, the notebook verifies and uses the extracted local files below. The notebooks do not write downloaded files to these folders or restore data from the ZIPs stored there.

| Task | Download source | Local fallback |
| --- | --- | --- |
| Clustering | Kaggle | `data/clustering/marketing_campaign.csv` |
| Classification | UCI | `data/classification/online_shoppers_intention.csv` |
| Text mining | UCI | `data/text_mining/amazon_cells_labelled.txt`, `data/text_mining/imdb_labelled.txt`, `data/text_mining/yelp_labelled.txt` |

For the packaged project, start Jupyter in the assessment folder containing the three notebooks and `requirements.txt`. A standalone notebook can also download its dataset if its Python dependencies are installed. If the project folder cannot be found, the notebook uses the kernel’s working directory as its base for `outputs/<task>/` and any local data fallback listed above. An offline standalone run needs the matching fallback files in that layout. Keep the original data files unchanged.

## Environment

On Windows with Python 3.13:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

On macOS or Linux with Python 3.13:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab
```

`requirements.txt` is the cross-platform dependency list. `requirements-lock.txt` records the original Windows installation and includes platform-specific packages; use it as a version record when reproducing on another operating system.