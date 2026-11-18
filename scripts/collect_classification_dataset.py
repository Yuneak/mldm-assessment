"""Download the original UCI data, keeping task files together."""
from pathlib import Path
from urllib.request import Request, urlopen
from tempfile import TemporaryDirectory
from zipfile import ZipFile, BadZipFile
import csv
import io

current = Path.cwd().resolve()
ROOT = next((p for p in (current, *current.parents)
             if (p / '02_classification.ipynb').exists()
             or (p / 'requirements.txt').exists()), current)
DATA_DIR = ROOT / 'data' / 'classification'
DATA_DIR.mkdir(parents=True, exist_ok=True)
DATA_FILE = DATA_DIR / 'online_shoppers_intention.csv'
ARCHIVE_FILE = DATA_DIR / 'online_shoppers_purchasing_intention.zip'
SOURCE_URL = 'https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset'
DOWNLOAD_URL = 'https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip'

def validate_csv(content):
    reader = csv.reader(io.StringIO(content.decode('utf-8-sig')))
    header = next(reader, [])
    if len(header) != 18 or not {'Revenue','PageValues','VisitorType','ProductRelated'}.issubset(header):
        raise ValueError('The CSV does not have the expected UCI columns.')
    count = 0
    for row in reader:
        if not row:
            continue
        if len(row) != 18:
            raise ValueError('The CSV has an incomplete row.')
        count += 1
    if not count:
        raise ValueError('The CSV is empty.')
    return count

def read_archive(path):
    with ZipFile(path) as z:
        files = [f for f in z.infolist() if Path(f.filename.replace('\\','/')).name == DATA_FILE.name]
        if len(files) != 1 or files[0].file_size > 20_000_000:
            raise ValueError('The expected CSV is missing or unexpectedly large.')
        content = z.read(files[0])
    validate_csv(content)
    return content

if DATA_FILE.exists():
    record_count = validate_csv(DATA_FILE.read_bytes())
    collection_status = 'Reused the validated local CSV; no download was needed.'
else:
    content = None
    if ARCHIVE_FILE.exists():
        try:
            content = read_archive(ARCHIVE_FILE)
        except (BadZipFile, ValueError, UnicodeError, OSError):
            print('The saved ZIP could not be used; trying the UCI download.')
    with TemporaryDirectory(prefix='collection_', dir=DATA_DIR) as temp:
        temp = Path(temp)
        if content is None:
            print('Downloading Online Shoppers Purchasing Intention from UCI...')
            try:
                with urlopen(Request(DOWNLOAD_URL, headers={'User-Agent':'MLDM-assessment/1.0'}), timeout=60) as response:
                    payload = response.read(50_000_001)
                if len(payload) > 50_000_000:
                    raise ValueError('The download is unexpectedly large.')
                archive = temp / 'dataset.zip'
                archive.write_bytes(payload)
                content = read_archive(archive)
                archive.replace(ARCHIVE_FILE)
            except Exception as error:
                raise RuntimeError('The first download needs internet access to UCI. No incomplete CSV was accepted.') from error
            collection_status = 'Downloaded and validated the dataset from UCI.'
        else:
            collection_status = 'Restored the CSV from the saved ZIP.'
        target = temp / DATA_FILE.name
        target.write_bytes(content)
        target.replace(DATA_FILE)
    record_count = validate_csv(DATA_FILE.read_bytes())
print(collection_status)
print(f'Sessions: {record_count:,}')
print('Dataset:', DATA_FILE)
