"""Build the sentiment task with simple aims and executed-result observations."""
from pathlib import Path
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1]
cells=[]
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def block(title,aim,source,key):
    md(title+'\n\n'+aim)
    cells.append(nbf.v4.new_code_cell(source.strip()))
    cell=nbf.v4.new_markdown_cell('The observations for this step will be added after execution.')
    cell.metadata['text_result']=key
    cells.append(cell)

md('''# Sentiment analysis of review sentences
## Task 3 — Text mining

**Research question:** How well can a TF-IDF and logistic-regression approach identify positive and negative sentiment in Amazon, IMDb and Yelp sentences, and what limitations appear across these domains?

I aim to turn review sentences into numerical features, learn from their supplied sentiment labels, and evaluate predictions on separate sentences. I also explore frequent language, create word clouds, examine mistakes and consider possible business uses. This task requires one appropriate sentiment approach; I compare settings within that approach rather than introduce unnecessary extra algorithms.''')
block('## Dataset Collection',
'''I collect UCI's Sentiment Labelled Sentences dataset automatically into `data/text_mining/`. The code checks for the three original text files, restores them from the ZIP when available, or downloads the ZIP from UCI. A first download requires internet access, while later runs can use the checked local copies.

Each record ends with a tab and a label of 0 or 1. I read these labels explicitly rather than allow quotation marks to change how records are parsed. Two IMDb records span multiple physical lines; I join their continuation text to keep the original labelled sentences together.''',
(ROOT/'scripts/collect_text_dataset.py').read_text(encoding='utf-8'),'collection')
block('## 1. Setup and reproducibility',
'''I prepare the shared environment, a fixed random seed and this task's output folder. I use existing project libraries, including wordcloud, so this notebook does not need a separate environment or an external language-model service.''',
'''import sys,json,re,html,unicodedata,hashlib,platform
from datetime import datetime,timezone
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from wordcloud import WordCloud,STOPWORDS
from sklearn.model_selection import StratifiedGroupKFold,GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,
    confusion_matrix,classification_report,roc_auc_score,ConfusionMatrixDisplay)
from threadpoolctl import threadpool_limits
from IPython.display import display

SEED=42
thread_limit=threadpool_limits(limits=1)
OUT=ROOT/'outputs'/'text_mining'
OUT.mkdir(parents=True,exist_ok=True)
sns.set_theme(style='whitegrid')
plt.rcParams['figure.dpi']=110
def showfig(name):
    plt.tight_layout()
    plt.savefig(OUT/f'{name}.png',dpi=170,bbox_inches='tight')
    plt.show()
notes={'collection':f'{collection_status} Each domain contains 1,000 labelled sentences. All three files are available in data/text_mining/.'}
print('Python:',sys.executable)
print('Versions:',platform.python_version(),pd.__version__,sklearn.__version__)
print('Output folder:',OUT)
notes['setup']='The environment output identifies the interpreter and library versions for this run. Figures and tables are stored under outputs/text_mining/, keeping them separate from the other tasks.' ''','setup')
block('## 2. Dataset description and text preparation',
'''The [UCI dataset](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences) contains sentences from product, film and restaurant reviews. Its labels are supplied by the dataset: 0 means negative and 1 means positive. The creators deliberately selected clearly positive or negative sentences and balanced the classes. Neutral sentiment and natural satisfaction rates are therefore outside its scope.

I retain the raw sentences and create a separate cleaned version. I standardise text case, whitespace and character forms, remove HTML tags and expand common negative contractions. For example, “isn't good” becomes “is not good”. I keep negation words and do not remove stop words from the model, because small words can change sentiment. I also avoid stemming or lemmatisation, keeping the preparation simple and preserving readable words.

I do not discard matching sentences automatically. Short phrases may genuinely occur more than once, and ambiguous phrases can even have different supplied labels. I check these patterns and later keep matching cleaned text together during splitting.''',
'''records=[]; file_hashes={}
for domain,filename in FILES.items():
    content=(DATA_DIR/filename).read_bytes()
    file_hashes[filename]=hashlib.sha256(content).hexdigest()
    for number,(text,label) in enumerate(parse_sentences(content),1):
        records.append({'domain':domain,'source_record':number,'text':text,'sentiment':label})
df=pd.DataFrame(records)
def clean_text(text):
    text=unicodedata.normalize('NFKC',html.unescape(text)).replace('’',"'").lower()
    text=re.sub(r'<[^>]+>',' ',text)
    text=re.sub(r"\\bwon't\\b",'will not',text)
    text=re.sub(r"\\bcan't\\b",'can not',text)
    text=re.sub(r"\\bcannot\\b",'can not',text)
    text=re.sub(r"n't\\b",' not',text)
    return re.sub(r'\\s+',' ',text).strip()
df['clean_text']=df.text.map(clean_text)
df['word_count']=df.clean_text.str.split().str.len()
df['characters']=df.text.str.len()
assert df.sentiment.isin([0,1]).all() and df.clean_text.str.len().gt(0).all()
domain_counts=pd.crosstab(df.domain,df.sentiment).rename(columns={0:'negative',1:'positive'})
display(domain_counts)
display(df[['domain','text','clean_text','sentiment']].head())
repeated=int(df.clean_text.duplicated().sum())
conflicts=int((df.groupby('clean_text').sentiment.nunique()>1).sum())
print('Repeated cleaned text after first occurrence:',repeated)
print('Cleaned-text groups with conflicting labels:',conflicts)
print('Empty texts:',int(df.clean_text.eq('').sum()))
print('Physical IMDb lines:',len((DATA_DIR/FILES['IMDb']).read_text(encoding='utf-8-sig').splitlines()))
domain_counts.to_csv(OUT/'source_domain_counts.csv')
notes['quality']=(f'The parser retains all {len(df):,} labelled sentences: 500 positive and 500 negative in each domain. '
    f'IMDb contains 1,002 physical lines but 1,000 labelled records because two records continue onto another line. '
    f'There are {repeated} repeated cleaned texts after their first occurrence and {conflicts} text groups with conflicting labels. '
    'These records are retained, but matching cleaned texts will not cross evaluation boundaries. '
    'The 50/50 sentiment distribution was created by sampling; it is not evidence that half of real customers are satisfied.')''','quality')
block('## 3. Separate training and test sentences',
'''I reserve approximately 20% of records for a final test and use the remaining 80% for training and cross-validation. The split aims to preserve both domain and sentiment proportions. Identical cleaned sentences stay in the same split, including any conflicting labels, so the model cannot benefit from seeing a matching sentence during training.

The cleaning above uses fixed rules, not statistics learned from all sentences. The vocabulary and TF-IDF weights will be learned later from training folds only. I keep the decision threshold at 0.5 because this is a balanced two-label benchmark and no business error costs have been provided.''',
'''groups=pd.util.hash_pandas_object(df.clean_text,index=False).to_numpy()
strata=df.domain+'_'+df.sentiment.astype(str)
splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
train_idx,test_idx=next(splitter.split(df,strata,groups))
train=df.iloc[train_idx].copy(); test=df.iloc[test_idx].copy()
g_train=groups[train_idx]; g_test=groups[test_idx]
assert not set(g_train)&set(g_test)
assert len(train)+len(test)==len(df)
split_table=pd.crosstab(pd.Series(np.where(df.index.isin(test_idx),'test','training'),index=df.index),[df.domain,df.sentiment])
display(split_table)
split_table.to_csv(OUT/'split_counts.csv')
pd.DataFrame({'source_row':df.index,'split':np.where(df.index.isin(test_idx),'test','training'),'text_group':groups}).to_csv(OUT/'data_splits.csv',index=False)
notes['splits']=(f'The split contains {len(train):,} training records and {len(test):,} test records. '
    f'Positive shares are {train.sentiment.mean():.1%} and {test.sentiment.mean():.1%}, respectively. '
    'No cleaned-text group appears in both. I do not use the test set to choose vocabulary, model settings or a new threshold. '
    'This protects against exact cleaned-text overlap, not every possible near-duplicate or shared original review, because original review IDs are unavailable.')''','splits')
block('## 4. Exploratory analysis of the training text',
'''I explore training sentences to understand length, sentiment balance and common language before fitting the model. I compare domains because words that matter in a product review may differ from words used in film or restaurant reviews.

The data contains public review excerpts, but public access does not remove privacy or fairness concerns. I limit examples to short local inspection and do not infer sensitive personal traits. Dialect, sarcasm, mixed opinions and unfamiliar language can cause mistakes. A binary label cannot represent all the meaning in a sentence.''',
'''display(train.groupby('domain').agg(sentences=('text','size'),median_words=('word_count','median'),
                                  mean_words=('word_count','mean'),positive_share=('sentiment','mean')))
fig,axes=plt.subplots(1,3,figsize=(15,4))
sns.countplot(data=train,x='domain',hue='sentiment',ax=axes[0]); axes[0].set_title('Training sentiment counts: 0 negative, 1 positive')
sns.histplot(data=train,x='word_count',hue='sentiment',bins=30,element='step',ax=axes[1]); axes[1].set_title('Training sentence lengths')
sns.boxplot(data=train,x='domain',y='word_count',ax=axes[2]); axes[2].set_title('Length by domain')
showfig('01_training_text_eda')
display(train[['word_count','characters']].describe().T)
notes['eda']=(f'The training median sentence length is {train.word_count.median():.0f} whitespace-separated words, '
    f'with a maximum of {train.word_count.max():.0f}. The histograms and boxplots show whether a few long sentences stretch the scale. '
    'The plots describe this selected sample, not the length or satisfaction pattern of all reviews. '
    'Long sentences can contain mixed opinions, while short ones may lack the context needed to interpret their label.')''','eda')
block('## 5. Frequent words and sentiment word clouds',
'''I create separate positive and negative word clouds using training sentences only. Larger words occur more often within that displayed class. This is a view of frequency, not proof that a word is uniquely positive or negative.

For readable plots, I exclude common display words using wordcloud's stop-word list, but retain “not”, “no” and “nor”. This plotting choice is separate from model preparation: the classifier keeps stop words. I also save frequency tables because they show exact counts more clearly than a cloud.''',
'''plot_stopwords=set(STOPWORDS)-{'not','no','nor'}
def plot_tokens(text):
    return [w for w in re.findall(r"[a-z]+(?:'[a-z]+)?",text) if w not in plot_stopwords and len(w)>1]
frequencies={}
fig,axes=plt.subplots(1,2,figsize=(14,5))
for ax,label,title in zip(axes,[0,1],['Negative training sentences','Positive training sentences']):
    counts=Counter(word for text in train.loc[train.sentiment==label,'clean_text'] for word in plot_tokens(text))
    frequencies[label]=counts
    cloud=WordCloud(width=900,height=500,background_color='white',random_state=SEED,
                    collocations=False,max_words=70).generate_from_frequencies(counts)
    ax.imshow(cloud,interpolation='bilinear'); ax.axis('off'); ax.set_title(title)
    table=pd.DataFrame(counts.most_common(),columns=['word','count'])
    table.to_csv(OUT/f'training_word_counts_{label}.csv',index=False)
    display(table.head(12))
showfig('02_sentiment_wordclouds')
domain_terms=[]
for domain in FILES:
    counts=Counter(w for text in train.loc[train.domain==domain,'clean_text'] for w in plot_tokens(text))
    domain_terms.extend({'domain':domain,'word':w,'count':n} for w,n in counts.most_common(10))
domain_terms=pd.DataFrame(domain_terms)
display(domain_terms)
domain_terms.to_csv(OUT/'training_domain_terms.csv',index=False)
notes['words']=('The most frequent plotted negative words are '+', '.join(w for w,_ in frequencies[0].most_common(5))
    +', while the positive list begins '+', '.join(w for w,_ in frequencies[1].most_common(5))
    +'. A word can appear in both clouds with different meanings, such as praise versus a negated phrase. '
    'Domain nouns also appear because these texts discuss different products and services. The clouds suggest language to investigate, '
    'but I do not use their sizes as sentiment scores or identify specific business defects from word frequency alone.')''','words')
block('## 6. TF-IDF representation and sentiment model',
'''I represent each sentence with TF-IDF. A word or phrase receives weight based on its presence in the sentence and how widely it occurs across training sentences. This creates a sparse numerical table, with most entries zero because each sentence contains only a small part of the vocabulary.

I use logistic regression because it works well with sparse text features and lets me examine learned word weights. I compare individual words with words plus adjacent two-word phrases, which can represent expressions such as “not good”. I compare C values of 0.1, 1 and 10 and minimum document frequencies of one or two. Smaller C applies stronger regularisation.

The pipeline learns vocabulary and weights separately inside each training fold. Three group-aware cross-validation folds select the setting with the highest macro F1, giving equal importance to positive and negative sentiment. I retain negation, avoid oversampling because the supplied classes are balanced, and compare the final model with a majority-label reference. TF-IDF cannot understand full context, irony or word order beyond its short phrases.''',
'''def sentiment_pipeline(C=1,ngram_range=(1,2),min_df=1):
    return Pipeline([('tfidf',TfidfVectorizer(lowercase=False,ngram_range=ngram_range,
                        min_df=min_df,max_features=10000,sublinear_tf=True,stop_words=None)),
                     ('model',LogisticRegression(C=C,max_iter=2000,random_state=SEED))])
cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED)
for a,b in cv.split(train.clean_text,train.sentiment,g_train):
    assert not set(g_train[a])&set(g_train[b])
grid={'tfidf__ngram_range':[(1,1),(1,2)],'tfidf__min_df':[1,2],'model__C':[.1,1,10]}
search=GridSearchCV(sentiment_pipeline(),grid,scoring='f1_macro',cv=cv,n_jobs=1,error_score='raise',return_train_score=True)
search.fit(train.clean_text,train.sentiment,groups=g_train)
best=search.best_estimator_
cv_results=pd.DataFrame(search.cv_results_)[['params','mean_test_score','std_test_score','mean_train_score','rank_test_score']]
display(cv_results.sort_values('rank_test_score'))
cv_results.to_csv(OUT/'cross_validation_results.csv',index=False)
print('Selected settings:',search.best_params_)
print('Training CV macro F1:',search.best_score_)
print('Vocabulary size:',len(best.named_steps['tfidf'].vocabulary_))
dummy=DummyClassifier(strategy='most_frequent').fit(np.zeros((len(train),1)),train.sentiment)
notes['training']=(f'I compared 12 settings. The selected settings are {search.best_params_}, with mean training CV macro F1 '
    f'{search.best_score_:.3f}. The fitted vocabulary contains {len(best.named_steps["tfidf"].vocabulary_):,} terms. '
    'The vocabulary comes from training only, not from the word clouds or the test sentences. '
    'Cross-validation selects a setting; it does not replace the final test. The model threshold remains 0.5.')''','training')
block('## 7. Final test results and domain comparison',
'''I evaluate the fixed model on the held-out sentences. I report accuracy, macro F1 and precision, recall and F1 for each sentiment. Accuracy is more informative here than in the shopping task because the supplied classes are approximately balanced, but I still inspect both classes separately.

I compare each domain to avoid hiding weak performance behind one overall score. These domain scores use relatively small samples, so small differences should not be treated as firm rankings. I also estimate an approximate macro-F1 range by resampling test text groups. This captures sample variation for the fixed model, not all possible future datasets.''',
'''def metrics(actual,pred):
    return {'accuracy':accuracy_score(actual,pred),'macro_f1':f1_score(actual,pred,average='macro',zero_division=0),
            'positive_precision':precision_score(actual,pred,zero_division=0),
            'positive_recall':recall_score(actual,pred,zero_division=0)}
prob=best.predict_proba(test.clean_text)[:,1]
pred=(prob>=.5).astype(int)
dummy_pred=dummy.predict(np.zeros((len(test),1)))
evaluation=pd.DataFrame([{'method':'TF-IDF + logistic regression',**metrics(test.sentiment,pred)},
                         {'method':'Majority-label reference',**metrics(test.sentiment,dummy_pred)}])
display(evaluation.round(4))
print(classification_report(test.sentiment,pred,target_names=['Negative','Positive'],zero_division=0))
evaluation.to_csv(OUT/'test_results.csv',index=False)
report=pd.DataFrame(classification_report(test.sentiment,pred,target_names=['Negative','Positive'],zero_division=0,output_dict=True)).T
report.to_csv(OUT/'test_classification_report.csv')
fig,axes=plt.subplots(1,2,figsize=(12,4))
ConfusionMatrixDisplay.from_predictions(test.sentiment,pred,display_labels=['Negative','Positive'],colorbar=False,ax=axes[0])
axes[0].set_title('Held-out sentiment predictions')
domain_results=[]
for domain in FILES:
    mask=(test.domain==domain).to_numpy()
    domain_results.append({'domain':domain,'test_sentences':int(mask.sum()),**metrics(test.sentiment[mask],pred[mask])})
domain_results=pd.DataFrame(domain_results)
display(domain_results.round(4))
sns.barplot(data=domain_results,x='domain',y='macro_f1',ax=axes[1]); axes[1].set(ylim=(0,1),title='Test macro F1 by domain')
showfig('03_test_results')
domain_results.to_csv(OUT/'test_domain_results.csv',index=False)
rng=np.random.default_rng(SEED)
group_rows=[np.flatnonzero(g_test==g) for g in np.unique(g_test)]
bootstrap=[]
for _ in range(300):
    idx=np.concatenate([group_rows[j] for j in rng.integers(0,len(group_rows),len(group_rows))])
    bootstrap.append(f1_score(test.sentiment.iloc[idx],pred[idx],average='macro',zero_division=0))
lower,upper=np.quantile(bootstrap,[.025,.975])
print('Approximate group-bootstrap macro-F1 range:',lower,upper)
score=evaluation.iloc[0]
tn,fp,fn,tp=confusion_matrix(test.sentiment,pred,labels=[0,1]).ravel()
notes['test']=(f'The model achieves test accuracy {score.accuracy:.1%} and macro F1 {score.macro_f1:.3f}, '
    f'compared with {evaluation.iloc[1].accuracy:.1%} accuracy for the majority reference. '
    f'It correctly identifies {tn} negative and {tp} positive sentences, labels {fp} negatives as positive, '
    f'and labels {fn} positives as negative. The approximate macro-F1 range is {lower:.3f}–{upper:.3f}. '
    +'Domain macro F1 values are '+', '.join(f'{r.domain}: {r.macro_f1:.3f}' for _,r in domain_results.iterrows())
    +'. These are held-out results from a balanced, clearly polar sample; they do not establish performance on neutral, mixed or naturally distributed feedback.')''','test')
block('## 8. Exploratory transfer to an unseen domain',
'''I check whether a model trained on two domains can handle the third. For each target domain, I use only the other two domains from the training split and evaluate on the target domain's existing test sentences. Any matching target-test text is excluded from the transfer training set.

I use a predeclared C of 1, one- and two-word phrases and minimum frequency one, rather than tune on the target domain. This is an exploratory transfer check using the same held-out records, not a second independent test. It also uses fewer training sentences, so changes cannot be attributed only to domain differences. I do not change the main model based on these results.''',
'''transfer_rows=[]
for domain in FILES:
    target=test[test.domain==domain]
    source=train[train.domain!=domain]
    source=source[~source.clean_text.isin(target.clean_text)]
    assert not set(source.clean_text)&set(target.clean_text)
    assert domain not in source.domain.unique()
    model=sentiment_pipeline(C=1,ngram_range=(1,2),min_df=1)
    model.fit(source.clean_text,source.sentiment)
    target_pred=model.predict(target.clean_text)
    transfer_rows.append({'domain':domain,'training_sentences':len(source),'test_sentences':len(target),
                          **metrics(target.sentiment,target_pred)})
transfer=pd.DataFrame(transfer_rows)
display(transfer.round(4))
transfer.to_csv(OUT/'unseen_domain_results.csv',index=False)
comparison=domain_results[['domain','macro_f1']].rename(columns={'macro_f1':'mixed_domain_training'}).merge(
    transfer[['domain','macro_f1']].rename(columns={'macro_f1':'other_domains_only'}),on='domain')
comparison.set_index('domain').plot.bar(ylim=(0,1),figsize=(9,4),ylabel='Macro F1',title='Exploratory transfer comparison')
showfig('04_domain_transfer')
notes['transfer']=('Training only on the other two domains gives macro F1 of '
    +', '.join(f'{r.domain}: {r.macro_f1:.3f}' for _,r in transfer.iterrows())
    +'. I compare these with the main model to see how portable the approach appears. '
    'Different training sizes and fixed transfer settings also affect the comparison, so this is not a clean estimate of domain shift alone. '
    'A business would need labelled examples from its own setting before relying on this performance.')''','transfer')
block('## 9. Learned language, mistakes and practical insights',
'''I inspect learned word weights to see which terms push the model towards positive or negative predictions. These weights describe associations learned from this training sample; they are not universal definitions of sentiment.

I then inspect mistakes, including strongly scored errors. A score far from 0.5 is not proof that the prediction is trustworthy. The examples can reveal missing context, negation difficulties or mixed opinions, but this inspection is descriptive and is not used to retune the model after testing.''',
'''vocabulary=best.named_steps['tfidf'].get_feature_names_out()
weights=best.named_steps['model'].coef_[0]
terms=pd.DataFrame({'term':vocabulary,'positive_weight':weights}).sort_values('positive_weight')
display(terms.head(12)); display(terms.tail(12).sort_values('positive_weight',ascending=False))
terms.to_csv(OUT/'learned_term_weights.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(13,5))
terms.head(10).plot.barh(x='term',y='positive_weight',ax=axes[0],legend=False); axes[0].set_title('Terms associated with negative predictions')
terms.tail(10).plot.barh(x='term',y='positive_weight',ax=axes[1],legend=False); axes[1].set_title('Terms associated with positive predictions')
showfig('05_learned_terms')
predictions=test[['domain','source_record','text','clean_text','sentiment']].copy()
predictions['positive_score']=prob; predictions['prediction']=pred
predictions['score_distance_from_half']=np.abs(prob-.5)
errors=predictions[predictions.sentiment!=predictions.prediction].sort_values('score_distance_from_half',ascending=False)
display(errors[['domain','text','sentiment','prediction','positive_score']].head(8))
errors.to_csv(OUT/'test_errors.csv',index=False)
predictions.to_csv(OUT/'test_predictions.csv',index=False)
negative_terms=', '.join(terms.head(5).term)
positive_terms=', '.join(terms.tail(5).sort_values('positive_weight',ascending=False).term)
notes['interpretation']=(f'Negative-associated terms include {negative_terms}; positive-associated terms include {positive_terms}. '
    f'There are {len(errors)} test errors. The displayed examples show where word-based predictions disagree with the supplied labels, '
    'including some predictions far from 0.5. I cannot treat these scores as calibrated confidence. '
    'Word weights and frequency clouds suggest patterns to review, but neither establishes a specific product defect, a cause of dissatisfaction or the action that would improve it.')''','interpretation')
block('## 10. Conclusions, business recommendations and saved results',
'''I bring the evaluation, word patterns and errors together to answer the research question. A possible use is to assist human review of clearly positive or negative feedback, with uncertain and mixed cases passed to a person. I would not automatically delete criticism or make decisions about individuals from a sentiment score.

For a product or service team, I would first label a representative sample of its own feedback, including neutral and mixed opinions. I would then test the model on later feedback, review errors across language varieties and domains, and run a small assisted-review pilot. Useful pilot measures include time saved, missed complaints, reviewer agreement and correction rates. Word clouds alone do not justify changing a product or service.

The sample was deliberately balanced and excludes neutral sentiment, so I cannot infer real customer satisfaction rates or report a specific company's reputation from these results. I save the source fingerprints, splits, settings and outputs to make the experiment traceable.''',
'''assert len(predictions)==len(test)
assert np.isfinite(prob).all()
assert not set(train.clean_text)&set(test.clean_text)
manifest={'source_url':SOURCE_URL,'download_url':DOWNLOAD_URL,'source_file_sha256':file_hashes,
          'source_records':len(df),'training_records':len(train),'test_records':len(test),
          'seed':SEED,'selected_parameters':search.best_params_,'threshold':.5,
          'split':'Group-aware 80/20 split, stratified by domain and label',
          'group':'Exact cleaned sentence','python':platform.python_version(),'pandas':pd.__version__,
          'sklearn':sklearn.__version__,'executed_at_utc':datetime.now(timezone.utc).isoformat(),
          'test_macro_f1':float(score.macro_f1),'test_accuracy':float(score.accuracy)}
(OUT/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
notes['conclusion']=(f'TF-IDF with logistic regression identifies sentiment better than the majority reference on this held-out sample, '
    f'with accuracy {score.accuracy:.1%} and macro F1 {score.macro_f1:.3f}. '
    'The domain results, transfer experiment and mistakes show why performance should not be assumed to carry unchanged into another business. '
    'My recommendation is a human-assisted pilot after collecting suitable local labels, not fully automatic interpretation of every review. '
    'The checks pass, and the tables, five figures, error examples and source manifest are saved under outputs/text_mining/.')
(OUT/'explanation_notes.json').write_text(json.dumps(notes,indent=2),encoding='utf-8')
print('Checks passed. Outputs:',OUT)
display(pd.DataFrame({'file':[p.name for p in sorted(OUT.iterdir()) if p.is_file()]}))''','conclusion')
md('''## References

- Kotzias, D. (2015). *Sentiment labelled sentences* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C57604
- Kotzias, D., Denil, M., de Freitas, N., & Smyth, P. (2015). From group to individual labels using deep features. In *Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 597–606). https://doi.org/10.1145/2783258.2783380
- scikit-learn developers. (n.d.). *Feature extraction*. https://scikit-learn.org/stable/modules/feature_extraction.html
- scikit-learn developers. (n.d.). *TfidfVectorizer*. https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- scikit-learn developers. (n.d.). *Metrics and scoring: Quantifying the quality of predictions*. https://scikit-learn.org/stable/modules/model_evaluation.html

I use the UCI description and included readme to understand the labels and sampling limitations. The original paper gives the dataset's research context; my TF-IDF approach is different from its deep-feature method. The software documentation explains the representation and evaluation tools.''')
for cell in cells:
    if cell.cell_type=='code': compile(cell.source,'text_notebook_cell','exec')
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python (MLDM shared .venv)','language':'python','name':'python3'},
                                         'language_info':{'name':'python','version':'3.13'}})
nbf.write(nb,ROOT/'03_text_mining.ipynb')
print('Built sentiment notebook.')
