from pathlib import Path
import re,json,html
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/'report/assets'
ASSETS.mkdir(exist_ok=True)
def notebook(name):
    n=json.loads((ROOT/name).read_text(encoding='utf-8'))
    return [c for c in n['cells'] if c['cell_type']=='code']
def joined(s): return ''.join(s) if isinstance(s,list) else s
notebooks={1:notebook('01_clustering.ipynb'),2:notebook('02_classification.ipynb'),3:notebook('03_text_mining.ipynb')}
specs={
 'c1_data':(1,2,[(0,4),(7,10)],[0],11),
 'c1_prepare':(1,4,[(0,5),(7,11)],[0],9),
 'c1_models':(1,5,[(0,4),(7,10)],[0],9),
 'c1_stability':(1,7,[(5,8),(10,13)],[1,2],15),
 'c2_data':(2,2,[(0,7),(9,12)],[0],5),
 'c2_prepare':(2,3,[(0,3),(11,14)],[0],7),
 'c2_models':(2,6,[(10,17)],[0],6),
 'c2_test':(2,9,[(0,6)],[1],9),
 'c3_data':(3,2,[(0,7)],[0,1],12),
 'c3_prepare':(3,3,[(0,9)],[0],7),
 'c3_models':(3,6,[(0,5),(9,12)],[0],4),
 'c3_test':(3,7,[(4,11)],[0,2],11),
}
screens=[]
for key,(task,cellidx,ranges,outputs,maxlines) in specs.items():
    cell=notebooks[task][cellidx]
    lines=joined(cell['source']).splitlines()
    source='\n'.join('\n'.join(f'{i+1:>2}  {lines[i]}' for i in range(a,min(b,len(lines)))) for a,b in ranges)
    pieces=[]
    for index in outputs:
        out=cell['outputs'][index]
        value=out.get('text',out.get('data',{}).get('text/plain',''))
        pieces.extend(joined(value).splitlines())
    output='\n'.join(pieces[:maxlines])
    evidence=f'''<!doctype html><meta charset="utf-8"><style>
    *{{box-sizing:border-box}}body{{margin:0;padding:18px;background:white;color:#111;font:17px Arial}}
    h1{{font-size:19px;margin:0 0 12px}}.label{{font-size:14px;color:#555;margin:12px 0 6px}}
    pre{{margin:0;padding:12px;background:#f5f6f7;white-space:pre-wrap;overflow-wrap:anywhere;font:17px/1.36 Consolas,monospace}}
    .output{{background:white;border-top:1px solid #ccc}}footer{{font-size:13px;color:#555;margin-top:10px}}
    </style><main><h1>Task {task} · Executed notebook cell {cell['execution_count']}</h1>
    <div class="label">Selected source lines (original line numbers)</div><pre>{html.escape(source)}</pre>
    <div class="label">Saved executed output (selected excerpt)</div><pre class="output">{html.escape(output)}</pre>
    <footer>Captured from the executed project notebook. Ellipses inside tables come from pandas display formatting.</footer></main>'''
    file=ASSETS/f'{key}.html'; file.write_text(evidence,encoding='utf-8')
    screens.append({'html':str(file),'png':str(ASSETS/f'{key}.png')})
(ASSETS/'screenshots.json').write_text(json.dumps(screens,indent=2),encoding='utf-8')

tables={
'clustering_metrics':[
 ['Method','Clusters','Silhouette ↑','DB ↓','CH ↑'],
 ['K-means','2','0.322','1.248','1,260.2'],['Ward','2','0.304','1.290','1,134.3']],
'customer_profiles':[
 ['Measure','Segment 0','Segment 1'],['Customers','1,158','1,082'],['Median spending','71','1,067.5'],
 ['Median purchases','6','19'],['Median web visits','7','4'],['Median recency (days)','49','51'],
 ['Recorded spending share','11.6%','88.4%']],
'classification_metrics':[
 ['Method','Threshold','Precision','Recall','F1','AP'],
 ['Logistic regression','0.21','0.293','0.581','0.389','0.326'],
 ['Random forest','0.59','0.350','0.469','0.401','0.355'],
 ['Always no purchase','0.50','0.000','0.000','0.000','0.155']],
'sentiment_metrics':[
 ['Evaluation','Sentences','Accuracy','Macro F1'],['Overall model','600','80.5%','0.805'],
 ['Majority reference','600','50.0%','0.333'],['Amazon','200','84.0%','0.840'],
 ['IMDb','200','77.0%','0.770'],['Yelp','200','80.5%','0.805']]
}
# Table images preserve readable comparison grids in the native document.
for key,rows in tables.items():
    header=''.join('<th>'+html.escape(x)+'</th>' for x in rows[0])
    body=''.join('<tr>'+''.join('<td>'+html.escape(x)+'</td>' for x in row)+'</tr>' for row in rows[1:])
    page='''<!doctype html><meta charset="utf-8"><style>body{margin:0;padding:12px;font:21px Arial;color:#111}
    table{border-collapse:collapse;width:100%}th,td{border:1px solid #c7cbd0;padding:13px 10px;text-align:left}
    th{background:#e5e8ed;font-weight:bold}tr:nth-child(even){background:#f6f7f9}</style>'''+f'<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>'
    file=ASSETS/f'{key}.html'; file.write_text(page,encoding='utf-8')
    screens.append({'html':str(file),'png':str(ASSETS/f'{key}.png')})
(ASSETS/'screenshots.json').write_text(json.dumps(screens,indent=2),encoding='utf-8')
(ASSETS/'tables.json').write_text(json.dumps(tables,indent=2),encoding='utf-8')
print('Prepared',len(screens),'HTML assets for screenshot rendering.')
