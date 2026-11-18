from pathlib import Path
import re,json
import pypdfium2 as pdfium
from pypdf import PdfReader
from PIL import Image,ImageOps,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
QA=ROOT/'report/qa'
source=ROOT/'report/00836807.pdf'
reader=PdfReader(source)
doc=pdfium.PdfDocument(str(source))
toc={}; task=None; summaries=[]
sections=['Title','Introduction','Datasets','EDA and data preprocessing','Models','Results analysis and discussion','Conclusions','References']
for i,page in enumerate(reader.pages):
    text=page.extract_text(extraction_mode='layout') or ''
    (QA/f'page-{i+1}.txt').write_text(text,encoding='utf-8')
    if i>=3:
        for line in text.splitlines():
            line=re.sub(r'\s+',' ',line).strip()
            match=re.match(r'Task ([123]) (Clustering analysis|Classification analysis|Text mining)$',line)
            if match:
                task=int(match.group(1)); toc[f'TASK{task}']=i+1
            if task and line in sections:
                toc.setdefault(f'T{task}S{sections.index(line)}',i+1)
    bitmap=doc[i].render(scale=1.5).to_pil().convert('RGB')
    bitmap.save(QA/f'page-{i+1}.png')
    summaries.append({'page':i+1,'text_words':len(text.split()),'beginning':text[:100].replace('\n',' ')})
for start in range(0,len(reader.pages),6):
    sheet=Image.new('RGB',(900,880),'#dddddd')
    draw=ImageDraw.Draw(sheet)
    for offset,num in enumerate(range(start+1,min(start+7,len(reader.pages)+1))):
        image=Image.open(QA/f'page-{num}.png')
        image.thumbnail((285,407))
        x=(offset%3)*300+7;y=(offset//3)*440+25
        sheet.paste(image,(x,y));draw.text((x,y-18),f'Page {num}',fill='black')
    sheet.save(QA/f'contact-{start//6+1}.png')
(QA/'toc_pages.json').write_text(json.dumps(toc,indent=2),encoding='utf-8')
(QA/'page_summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
print('Pages:',len(reader.pages))
print('Contents map:',toc)
print('Short pages:',[r for r in summaries if r['text_words']<30])
