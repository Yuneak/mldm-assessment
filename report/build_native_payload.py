from pathlib import Path
from PIL import Image
import re,json

ROOT=Path(__file__).resolve().parents[1]
report=(ROOT/'report/report.md').read_text(encoding='utf-8')
tables=json.loads((ROOT/'report/assets/tables.json').read_text(encoding='utf-8'))
declaration=('I confirm that this work is my own or has been completed in accordance with the requirements for coursework. '
'I have followed the Assessment Guidance, including any requirements relating to the use of Generative AI and acknowledged '
'all sources and contributions from others. I understand the University\'s Academic Misconduct Procedure, confirm that I am '
'fit to submit this assessment, and understand that Exceptional Circumstances claims relating to its quality or standard may not be considered.')

parts=re.split(r'(?m)^# Task ',report)[1:]
body_word_count=0
for part in parts:
    body=part.split('## References')[0]
    body=re.sub(r'\[\[(?:FIG|EVIDENCE|TABLE):[^|]+\|([^\]]+)\]\]',r'\1',body)
    body=re.sub(r'(?m)^#+\s*','',body)
    body_word_count+=len(body.split())
table_word_count=sum(len(' '.join(' '.join(row) for row in rows).split()) for rows in tables.values())
word_count=body_word_count+table_word_count+len(declaration.split())
assert 5400<=word_count<=6600,word_count

blocks=[]
def add(text,kind='body',**extra): blocks.append({'text':text,'kind':kind,**extra})
def image(path,caption=None):
    add(' ','image',path=str(path))
    if caption: add(caption,'caption')
image(ROOT/'report/assets/salford_logo.png')
add('Machine Learning and Data Mining with Python','title')
add('Clustering classification and sentiment analysis','subtitle')
add('University of Salford','cover')
add('MSc Artificial Intelligence','cover')
add('Module: Machine Learning and Data Mining','cover')
add('Student ID: @00836807','cover')
add(f'Word count: {word_count:,}','cover')
add('Declaration','front_heading',break_before=True)
add(declaration)
add('Table of contents','front_heading',break_before=True)
toc_blocks=[]
for task,title in [(1,'Clustering analysis'),(2,'Classification analysis'),(3,'Text mining')]:
    add(f'Task {task} {title}    {{{{TASK{task}}}}}','toc')
    for number,section in enumerate(['Title','Introduction','Datasets','EDA and data preprocessing','Models','Results analysis and discussion','Conclusions','References']):
        token=f'T{task}S{number}'
        add(f'    {section}    {{{{{token}}}}}','toc')
        toc_blocks.append({'token':token,'task':task,'section':section})

reference=False; task=0
for paragraph in re.split(r'\n\s*\n',report.strip()):
    lines=paragraph.splitlines()
    while lines and lines[0].startswith('#'):
        line=lines.pop(0)
        if line.startswith('# Task '):
            task=int(line.split()[2]); reference=False
            add(line[2:],'h1',break_before=True,task=task)
        elif line.startswith('## '):
            heading=line[3:].strip()
            reference=heading=='References'
            add(heading,'h2',task=task)
    paragraph='\n'.join(lines).strip()
    if not paragraph:
        continue
    match=re.fullmatch(r'\[\[(FIG|EVIDENCE|TABLE):([^|]+)\|(.+)\]\]',paragraph)
    if match:
        kind,key,caption=match.groups()
        path=ROOT/key if kind=='FIG' else ROOT/'report/assets'/f'{key}.png'
        image(path,caption)
        continue
    add(paragraph.replace('\n',' '),'reference' if reference else 'body')

text=''; image_requests=[]; styles=[]; ranges=[]
for block in blocks:
    start=1+len(text)
    text+=block['text']+'\n'
    end=1+len(text)
    block.update(start=start,end=end)
    rng={'startIndex':start,'endIndex':end,'tabId':'t.0'}
    kind=block['kind']
    if kind=='image':
        with Image.open(block['path']) as im: w,h=im.size
        if block['path'].endswith('salford_logo.png'): width=175; height=width*h/w
        else:
            width=min(475,420*w/h)
            height=width*h/w
        image_requests.append({'path':block['path'],'index':start,'width':width,'height':height})
        styles.append({'updateParagraphStyle':{'range':rng,'paragraphStyle':{'alignment':'CENTER','keepWithNext':True,'spaceAbove':{'magnitude':8,'unit':'PT'},'spaceBelow':{'magnitude':3,'unit':'PT'}},'fields':'alignment,keepWithNext,spaceAbove,spaceBelow'}})
    elif kind in ['h1','h2','front_heading','title','subtitle']:
        named={'h1':'HEADING_1','h2':'HEADING_2','title':'TITLE','subtitle':'SUBTITLE','front_heading':'HEADING_1'}[kind]
        pstyle={'namedStyleType':named,'keepWithNext':True,'spaceAbove':{'magnitude':14 if kind=='h2' else 18,'unit':'PT'},'spaceBelow':{'magnitude':7,'unit':'PT'}}
        if block.get('break_before'): pstyle['pageBreakBefore']=True
        if kind in ['title','subtitle']: pstyle['alignment']='CENTER'
        styles.append({'updateParagraphStyle':{'range':rng,'paragraphStyle':pstyle,'fields':','.join(pstyle)}})
        styles.append({'updateTextStyle':{'range':rng,'textStyle':{'bold':kind!='subtitle','foregroundColor':{'color':{'rgbColor':{}}},'fontSize':{'magnitude':{'h1':17,'h2':12,'front_heading':17,'title':22,'subtitle':15}[kind],'unit':'PT'}},'fields':'bold,foregroundColor,fontSize'}})
    elif kind=='cover':
        styles.append({'updateParagraphStyle':{'range':rng,'paragraphStyle':{'alignment':'CENTER','spaceAbove':{'magnitude':12,'unit':'PT'},'spaceBelow':{'magnitude':5,'unit':'PT'}},'fields':'alignment,spaceAbove,spaceBelow'}})
    elif kind=='caption':
        styles.append({'updateTextStyle':{'range':rng,'textStyle':{'fontSize':{'magnitude':9.5,'unit':'PT'},'italic':True},'fields':'fontSize,italic'}})
        styles.append({'updateParagraphStyle':{'range':rng,'paragraphStyle':{'keepLinesTogether':True,'spaceBelow':{'magnitude':10,'unit':'PT'}},'fields':'keepLinesTogether,spaceBelow'}})
    elif kind=='reference':
        styles.append({'updateTextStyle':{'range':rng,'textStyle':{'fontSize':{'magnitude':10,'unit':'PT'}},'fields':'fontSize'}})
        styles.append({'updateParagraphStyle':{'range':rng,'paragraphStyle':{'indentStart':{'magnitude':18,'unit':'PT'},'indentEnd':{'magnitude':0,'unit':'PT'},'indentFirstLine':{'magnitude':0,'unit':'PT'}},'fields':'indentStart,indentFirstLine,indentEnd'}})
    elif kind=='toc':
        styles.append({'updateTextStyle':{'range':rng,'textStyle':{'fontSize':{'magnitude':10,'unit':'PT'}},'fields':'fontSize'}})
        styles.append({'updateParagraphStyle':{'range':rng,'paragraphStyle':{'lineSpacing':100,'spaceAbove':{'magnitude':0,'unit':'PT'},'spaceBelow':{'magnitude':3,'unit':'PT'}},'fields':'lineSpacing,spaceAbove,spaceBelow'}})
    ranges.append({'kind':kind,'text':block['text'],'start':start,'end':end,'task':block.get('task')})

allrange={'startIndex':1,'endIndex':len(text)+1,'tabId':'t.0'}
requests=[{'insertText':{'location':{'index':1,'tabId':'t.0'},'text':text}},
 {'updateDocumentStyle':{'documentStyle':{'pageSize':{'width':{'magnitude':595.28,'unit':'PT'},'height':{'magnitude':841.89,'unit':'PT'}},'marginTop':{'magnitude':50,'unit':'PT'},'marginBottom':{'magnitude':50,'unit':'PT'},'marginLeft':{'magnitude':54,'unit':'PT'},'marginRight':{'magnitude':54,'unit':'PT'}},'fields':'pageSize,marginTop,marginBottom,marginLeft,marginRight'}},
 {'updateTextStyle':{'range':allrange,'textStyle':{'weightedFontFamily':{'fontFamily':'Arial'},'fontSize':{'magnitude':11,'unit':'PT'},'foregroundColor':{'color':{'rgbColor':{}}}},'fields':'weightedFontFamily,fontSize,foregroundColor'}},
 {'updateParagraphStyle':{'range':allrange,'paragraphStyle':{'lineSpacing':115,'spaceAbove':{'magnitude':0,'unit':'PT'},'spaceBelow':{'magnitude':7,'unit':'PT'},'avoidWidowAndOrphan':True},'fields':'lineSpacing,spaceAbove,spaceBelow,avoidWidowAndOrphan'}},*styles]
# Explicit source links remain clickable in the native document.
for match in re.finditer(r'https://[^\s]+',text):
    requests.append({'updateTextStyle':{'range':{'startIndex':match.start()+1,'endIndex':match.end()+1,'tabId':'t.0'},'textStyle':{'link':{'url':match.group()}},'fields':'link'}})
payload={'requests':requests,'images':image_requests,'ranges':ranges,'toc':toc_blocks,
         'word_count':word_count,'body_word_count':body_word_count,'table_word_count':table_word_count,'text_length':len(text)}
(ROOT/'report/native_payload.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
(ROOT/'report/report_plain_text.txt').write_text(text,encoding='utf-8')
print('Report count:',word_count,'words, excluding contents and reference lists; includes declaration, captions and table text.')
print('Images:',len(image_requests),'requests:',len(requests),'characters:',len(text))
