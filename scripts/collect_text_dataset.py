"""Collect the three original sentiment sentence files from UCI."""
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile, BadZipFile
from tempfile import TemporaryDirectory

current = Path.cwd().resolve()
ROOT = next((p for p in (current,*current.parents) if (p/'03_text_mining.ipynb').exists()
             or (p/'requirements.txt').exists()),current)
DATA_DIR = ROOT/'data'/'text_mining'
DATA_DIR.mkdir(parents=True,exist_ok=True)
ARCHIVE_FILE = DATA_DIR/'sentiment_labelled_sentences.zip'
SOURCE_URL = 'https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences'
DOWNLOAD_URL = 'https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip'
FILES = {'Amazon':'amazon_cells_labelled.txt','IMDb':'imdb_labelled.txt','Yelp':'yelp_labelled.txt'}

def parse_sentences(content):
    records=[]
    continuation=[]
    for line_number,line in enumerate(content.decode('utf-8-sig').splitlines(),1):
        if not line.strip():
            continue
        parts=line.rsplit('\t',1)
        if len(parts)==1:
            continuation.append(line.strip())
            continue
        if parts[1].strip() not in {'0','1'} or not parts[0].strip():
            raise ValueError(f'Unexpected sentence or label at line {line_number}.')
        text=' '.join(continuation+[parts[0]])
        records.append((text,int(parts[1].strip())))
        continuation=[]
    if continuation:
        raise ValueError('A final sentence has no sentiment label.')
    if not records:
        raise ValueError('The sentence file is empty.')
    return records

def read_archive(path):
    result={}
    with ZipFile(path) as archive:
        for filename in FILES.values():
            matches=[f for f in archive.infolist() if Path(f.filename.replace('\\','/')).name==filename]
            if len(matches)!=1 or matches[0].file_size>2_000_000:
                raise ValueError('The expected sentence files are missing or unexpectedly large.')
            result[filename]=archive.read(matches[0])
            parse_sentences(result[filename])
    return result

if all((DATA_DIR/f).exists() for f in FILES.values()):
    for filename in FILES.values():
        parse_sentences((DATA_DIR/filename).read_bytes())
    collection_status='Reused the validated local sentence files.'
else:
    contents=None
    if ARCHIVE_FILE.exists():
        try:
            contents=read_archive(ARCHIVE_FILE)
        except (BadZipFile,ValueError,UnicodeError,OSError):
            print('The saved ZIP was unusable; trying a fresh UCI download.')
    with TemporaryDirectory(prefix='collection_',dir=DATA_DIR) as temp:
        temp=Path(temp)
        if contents is None:
            try:
                with urlopen(Request(DOWNLOAD_URL,headers={'User-Agent':'MLDM-assessment/1.0'}),timeout=60) as response:
                    payload=response.read(10_000_001)
                if len(payload)>10_000_000:
                    raise ValueError('The download is unexpectedly large.')
                archive=temp/'dataset.zip'
                archive.write_bytes(payload)
                contents=read_archive(archive)
                archive.replace(ARCHIVE_FILE)
            except Exception as error:
                raise RuntimeError('The first download requires internet access to UCI. No incomplete text files were accepted.') from error
            collection_status='Downloaded and validated the UCI sentence files.'
        else:
            collection_status='Restored the sentence files from the saved ZIP.'
        for filename,content in contents.items():
            temporary_file=temp/filename
            temporary_file.write_bytes(content)
            temporary_file.replace(DATA_DIR/filename)
print(collection_status)
for domain,filename in FILES.items():
    print(domain,len(parse_sentences((DATA_DIR/filename).read_bytes())),'sentences')
print('Folder:',DATA_DIR)
