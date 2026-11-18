"""Source for the notebook's self-contained Dataset Collection code cell."""
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile, BadZipFile
from tempfile import TemporaryDirectory
import csv
import io

# Use the project folder when available, or the current folder for a standalone notebook.
current = Path.cwd().resolve()
ROOT = next((folder for folder in (current, *current.parents)
             if (folder / '01_clustering.ipynb').exists()
             or (folder / 'requirements.txt').exists()), current)
DATA_DIR = ROOT / 'data' / 'clustering'
DATA_DIR.mkdir(parents=True, exist_ok=True)
DATA_FILE = DATA_DIR / 'marketing_campaign.csv'
ARCHIVE_FILE = DATA_DIR / 'customer-personality-analysis.zip'
DATASET_PAGE = 'https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis'
DOWNLOAD_URL = 'https://www.kaggle.com/api/v1/datasets/download/imakash3011/customer-personality-analysis'

def validate_customer_csv(content):
    """Reject empty downloads, HTML pages, and incomplete or unexpected tables."""
    rows = csv.reader(io.StringIO(content.decode('utf-8-sig')), delimiter='\t')
    header = next(rows, [])
    required = {'ID', 'Year_Birth', 'Income', 'Dt_Customer', 'Recency', 'MntWines',
                'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts',
                'MntGoldProds', 'NumWebPurchases', 'NumCatalogPurchases',
                'NumStorePurchases', 'NumDealsPurchases', 'NumWebVisitsMonth',
                'Kidhome', 'Teenhome', 'Response'}
    if len(header) != 29 or not required.issubset(header):
        raise ValueError('The downloaded file does not have the expected customer columns.')
    count = 0
    for row in rows:
        if not row:
            continue
        if len(row) != len(header):
            raise ValueError('The customer file contains an incomplete or malformed row.')
        count += 1
    if count == 0:
        raise ValueError('The customer file contains no records.')
    return count

def read_customer_archive(archive_path):
    # Read only the expected file, rather than extracting arbitrary archive paths.
    with ZipFile(archive_path) as archive:
        matches = [item for item in archive.infolist()
                   if Path(item.filename.replace('\\', '/')).name == DATA_FILE.name
                   and not item.is_dir()]
        if len(matches) != 1 or matches[0].file_size > 10_000_000:
            raise ValueError('The archive does not contain one expected customer CSV.')
        content = archive.read(matches[0])
    validate_customer_csv(content)
    return content

if DATA_FILE.exists():
    record_count = validate_customer_csv(DATA_FILE.read_bytes())
    collection_status = 'Reused the existing validated dataset; no download was needed.'
else:
    content = None
    if ARCHIVE_FILE.exists():
        try:
            content = read_customer_archive(ARCHIVE_FILE)
        except (BadZipFile, ValueError, UnicodeError, OSError):
            print('The saved archive could not be used; downloading a fresh copy.')
    # Temporary files are kept in the destination folder for atomic replacement.
    with TemporaryDirectory(prefix='collection_', dir=DATA_DIR) as temp_folder:
        temp_folder = Path(temp_folder)
        if content is None:
            print('Downloading Customer Personality Analysis from Kaggle...')
            try:
                request = Request(DOWNLOAD_URL, headers={'User-Agent': 'MLDM-assessment/1.0'})
                with urlopen(request, timeout=60) as response:
                    payload = response.read(50_000_001)
                if len(payload) > 50_000_000:
                    raise ValueError('The download is larger than expected.')
                temporary_archive = temp_folder / 'dataset.zip'
                temporary_archive.write_bytes(payload)
                content = read_customer_archive(temporary_archive)
                temporary_archive.replace(ARCHIVE_FILE)
            except Exception as error:
                raise RuntimeError(
                    'Dataset collection failed. An internet connection and access to '
                    f'Kaggle are required for the first download. Source: {DATASET_PAGE}. '
                    'The analysis has stopped rather than using an incomplete download.'
                ) from error
            collection_status = 'Downloaded and validated the dataset from Kaggle.'
        else:
            collection_status = 'Restored the dataset from the validated saved archive.'
        temporary_csv = temp_folder / DATA_FILE.name
        temporary_csv.write_bytes(content)
        temporary_csv.replace(DATA_FILE)
    record_count = validate_customer_csv(DATA_FILE.read_bytes())

print(collection_status)
print(f'Customer records: {record_count:,}')
print('Dataset saved at:', DATA_FILE)
