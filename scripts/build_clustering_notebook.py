from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

md('''# Customer segmentation using purchasing behaviour
## Task 1 — Clustering analysis

**Research question:** What customer segments can be identified from purchasing behaviour, how consistently do two clustering approaches recover them, and how could the results inform marketing decisions?

This notebook contains an exploratory, reproducible analysis of Customer Personality Analysis. Run every cell in order using the project's shared `.venv`. All results below are calculated from the downloaded source file. Read the explanations alongside the outputs; segment labels describe observed behaviour, not psychological personality or causal effects.

**Learning route:** inspect the records → construct meaningful features → put features on comparable scales → compare K-means and hierarchical clustering → test robustness → interpret customer profiles → propose measurable business experiments.''')
md('''## Dataset Collection

I collect the customer dataset directly from its Kaggle download link so that the notebook does not depend on a manually copied file or a Windows-specific path. The code creates `data/clustering/` inside the project folder, or inside the current working folder when this notebook is used on its own.

I first check for a usable local CSV. If it is missing, I try the saved ZIP before downloading a fresh copy. I check the columns and row structure before accepting the file, and read only the expected CSV from the ZIP. This avoids passing an empty download or a web error page into the analysis. A first download needs internet access to Kaggle; later runs can use the saved copy offline. The numerical analysis libraries still need to be installed in the selected Python environment.''')
code((ROOT / 'scripts/collect_clustering_dataset.py').read_text(encoding='utf-8'))
cells[-1].metadata['mldm_role'] = 'dataset_collection'
md('''**What I found:** The collection output reports whether the CSV was reused, restored from the ZIP or downloaded. It also shows the number of records and the actual local path. The original file contains 2,240 customers. I use this same `DATA_FILE` in the later loading cell, so the rest of the analysis does not depend on a manually entered location.''')
cells[-1].metadata['mldm_role'] = 'collection_result'
md('''## 1. Setup and reproducibility
The fixed seed makes stochastic experiments repeatable. One computational thread avoids excessive parallel overhead. Source data stays unchanged; tables and figures are exported to `outputs/clustering/`. This is descriptive clustering of the observed customer population, not supervised prediction: there are no true segment labels and no accuracy score.''')
code('''from pathlib import Path
import sys, json, hashlib, platform
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from IPython.display import display, Markdown
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (silhouette_score, silhouette_samples,
    davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score)
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram
from threadpoolctl import threadpool_limits

thread_limit = threadpool_limits(limits=1)
SEED = 42
# ROOT and DATA_FILE were established by the Dataset Collection cell.
DATA_FILE = ROOT / 'data/clustering/marketing_campaign.csv'
OUT = ROOT / 'outputs/clustering'
OUT.mkdir(parents=True, exist_ok=True)
sns.set_theme(style='whitegrid', context='notebook')
plt.rcParams['figure.dpi'] = 110
def showfig(name):
    plt.tight_layout()
    plt.savefig(OUT / f'{name}.png', dpi=170, bbox_inches='tight')
    plt.show()

print('Interpreter:', sys.executable)
print('Python:', platform.python_version(), '| pandas:', pd.__version__, '| sklearn:', sklearn.__version__)
print('Data:', DATA_FILE)
''')
md('''## 2. Dataset provenance, suitability and ethics

Source: [Akash Patel, Customer Personality Analysis, Kaggle](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis). The publisher describes customer demographics, spending on six product categories over the last two years, purchasing channels, recency and campaign responses. The data card attributes the dataset to Dr Omar Romero-Hernandez. The precise sampling frame, currency and extraction date are not established here; do not invent them or treat this as representative of all consumers.

Each row represents a customer record. Purchasing behaviour provides a natural basis for exploratory segmentation without pre-existing class labels. `Response` and previous campaign acceptances are **not** clustering targets or inputs. They are reserved for descriptive profiling, so response differences are not guaranteed by the feature definition.

Identifiers are excluded from distances and plots. Income and household attributes are used only for profiling, reducing their direct influence on segmentation; behavioural proxies can still reproduce social inequalities. Do not publish individual-level exports or use the groups to exclude vulnerable customers, infer personality, or set discriminatory prices. Use aggregate reporting and limited access. Public availability does not establish informed consent. Historical, undocumented sampling and self-selection limit generalisation. Marketing interventions need consent and experimental evaluation.''')
code('''df = pd.read_csv(DATA_FILE, sep='\\t')
assert df.shape[1] == 29, 'Check the file delimiter/version.'
source_hash = hashlib.sha256(DATA_FILE.read_bytes()).hexdigest()
print('Shape:', df.shape, '| SHA256:', source_hash)
display(df.head())
df.info()
quality = pd.DataFrame({'dtype': df.dtypes.astype(str), 'missing': df.isna().sum(),
                        'unique': df.nunique()})
display(quality)
print('Exact duplicate rows:', df.duplicated().sum())
print('Duplicate IDs:', df.ID.duplicated().sum())
print('Repeated non-ID profiles:', df.drop(columns='ID').duplicated().sum())
display(df.describe().T)
quality.to_csv(OUT / 'data_quality.csv')''')
md('''## 3. Exploratory analysis and data-quality decisions

We inspect distributions before transforming them. Spending values are non-negative and often right-skewed; a few very large values can dominate squared Euclidean distances. We retain distinct IDs with identical observed profiles because the file does not establish that these are duplicate people, and later test sensitivity to their removal.

No missing-income imputation is needed for clustering because income is not an input. Missing income remains missing in profile medians; report its count rather than fabricate values. Dates are parsed as day–month–year. An age reference year of 2014 is an **analytical convention** based on the latest enrolment year, not a confirmed observation date. Implausible birth years are flagged and omitted from age summaries, without discarding otherwise usable purchasing records. Constant fields contain no segmentation information.''')
code('''spend_cols = ['MntWines','MntFruits','MntMeatProducts','MntFishProducts','MntSweetProducts','MntGoldProds']
purchase_cols = ['NumWebPurchases','NumCatalogPurchases','NumStorePurchases']
behaviour_cols = spend_cols + purchase_cols + ['Recency','NumDealsPurchases','NumWebVisitsMonth']
assert df.ID.is_unique, 'Resolve duplicate IDs before proceeding.'
assert df[behaviour_cols].notna().all().all()
assert (df[behaviour_cols] >= 0).all().all()
work = df.copy()
work['EnrolmentDate'] = pd.to_datetime(work.Dt_Customer, format='%d-%m-%Y', errors='raise')
REFERENCE_YEAR = int(work.EnrolmentDate.dt.year.max())
age = REFERENCE_YEAR - work.Year_Birth
work['AgeAtReferenceYear'] = age.where(age.between(18,100))
work['TotalSpend'] = work[spend_cols].sum(axis=1)
work['TotalPurchases'] = work[purchase_cols].sum(axis=1)
work['Children'] = work.Kidhome + work.Teenhome
print('Enrolment range:', work.EnrolmentDate.min(), 'to', work.EnrolmentDate.max())
print('Age reference year:', REFERENCE_YEAR, '| flagged ages:', work.AgeAtReferenceYear.isna().sum())
print('Constant columns:', list(df.columns[df.nunique() <= 1]))
print('Income missing:', work.Income.isna().sum(), '| income maximum:', work.Income.max())
print('Zero channel purchase counts:', (work.TotalPurchases == 0).sum())
print('Deal counts above summed channel counts:', (work.NumDealsPurchases > work.TotalPurchases).sum())
display(work[['TotalSpend','TotalPurchases','Recency','NumWebVisitsMonth','Income']].describe().T)

fig, axes = plt.subplots(2,3,figsize=(13,7))
for ax,col in zip(axes.flat,['TotalSpend','TotalPurchases','Recency','NumWebVisitsMonth','Income','AgeAtReferenceYear']):
    sns.histplot(work[col],bins=35,ax=ax)
    ax.set_title(col)
showfig('01_distributions')
fig,ax=plt.subplots(figsize=(10,8))
sns.heatmap(work[spend_cols+purchase_cols+['Recency','NumWebVisitsMonth']].corr(),cmap='vlag',center=0,ax=ax)
ax.set_title('Correlations among original behavioural variables')
showfig('02_correlations')''')
md('''## 4. Construct and preprocess clustering features

We use six numerical behavioural features: total spending, summed purchasing-channel counts, recency, monthly web visits, web purchase share and catalogue purchase share. Store share is omitted because channel shares sum to one for customers with recorded purchases. A separate total is used instead of also including every product amount, avoiding repeated weighting of the same spending behaviour. The trade-off is that product preferences are profiled afterwards rather than driving the groups.

Channel counts may not cover identical measurement periods, so their sum and shares are operational proxies, not audited transaction frequencies. For zero total counts, shares are set to zero, meaning no observed channel activity rather than an actual channel preference. Deal counts are kept for profiling because their relationship to channel totals needs caution.

`log1p` compresses high spending, purchasing counts and web visits while preserving zero. Standardisation then gives each transformed feature unit variance. Recency and shares are not logged. We do **not** automatically remove high spenders or clip behaviour. The sensitivity checks assess feature choices and repeated profiles. Six equally scaled variables still constitute a modelling judgement, and correlated dimensions can retain extra influence.''')
code('''denom = work.TotalPurchases.replace(0, np.nan)
work['WebShare'] = (work.NumWebPurchases / denom).fillna(0)
work['CatalogShare'] = (work.NumCatalogPurchases / denom).fillna(0)
features = ['TotalSpend','TotalPurchases','Recency','NumWebVisitsMonth','WebShare','CatalogShare']
log_cols = ['TotalSpend','TotalPurchases','NumWebVisitsMonth']
raw_features = work[features].copy()
transformed = raw_features.copy()
transformed[log_cols] = np.log1p(transformed[log_cols])
scaler = StandardScaler()
X = scaler.fit_transform(transformed)
assert np.isfinite(X).all()
display(pd.DataFrame({'raw_skew':raw_features.skew(), 'transformed_skew':transformed.skew()}))
display(pd.DataFrame(X,columns=features).describe().T)
fig,axes=plt.subplots(1,2,figsize=(11,4))
sns.histplot(work.TotalSpend,bins=40,ax=axes[0]); axes[0].set_title('Original spending')
sns.histplot(transformed.TotalSpend,bins=40,ax=axes[1]); axes[1].set_title('log(1 + spending)')
showfig('03_transformation')''')
md('''## 5. Algorithms, assumptions and experimental design

**K-means** alternates between assigning each record to its nearest centroid and updating centroids to minimise within-cluster squared distances. We use k-means++ initialisation, 30 starts, `max_iter=500`, `tol=1e-4`, and a fixed seed. Multiple starts reduce poor local solutions; they do not establish that the groups are real. It is efficient and can assign future records using frozen preprocessing and centroids, but favours compact groups and is sensitive to scales and unusual values.

**Agglomerative hierarchical clustering with Ward linkage** starts with individual records and repeatedly merges the pair of groups giving the smallest increase in within-group variance. Ward uses Euclidean geometry here. Its hierarchy helps investigate nested structure and it does not depend on random initialisation, but early merges cannot be reversed. It is more computationally expensive and does not provide a native prediction rule for new customers. Both methods favour compact variance-based groups, so agreement is not proof of validity under other geometries.

We compare k=2 through 8 on exactly the same feature matrix. The primary selection rule is the highest **full-data silhouette** for each method among candidates whose smallest segment contains at least 5% of customers. The 5% threshold is a declared operational constraint against tiny marketing groups, not a universal statistical rule. We report all candidates and use other metrics, stability and profiles to qualify the result rather than pretending a single score establishes the true number of segments.

Silhouette compares each record's average distance within its group with its nearest alternative group; larger is better (range −1 to 1). Davies–Bouldin measures relative scatter/centre separation, with smaller better. Calinski–Harabasz measures between/within dispersion, with larger better. These are internal geometric measures, not accuracy, commercial value, or independent confirmation of the selection criterion. Inertia always tends to fall as k increases and is used only as a supporting plot. See the scikit-learn references below.''')
code('''def make_model(method,k,seed=SEED):
    if method == 'KMeans':
        return KMeans(n_clusters=int(k),init='k-means++',n_init=30,max_iter=500,tol=1e-4,random_state=seed)
    return AgglomerativeClustering(n_clusters=int(k),linkage='ward',metric='euclidean')

rows, labels_by, models = [], {}, {}
for method in ['KMeans','Ward']:
    for k in range(2,9):
        model = make_model(method,k)
        labels = model.fit_predict(X)
        counts = np.bincount(labels)
        rows.append({'method':method,'k':k,'silhouette':silhouette_score(X,labels),
                     'davies_bouldin':davies_bouldin_score(X,labels),
                     'calinski_harabasz':calinski_harabasz_score(X,labels),
                     'smallest_fraction':counts.min()/len(X),
                     'inertia':getattr(model,'inertia_',np.nan)})
        labels_by[(method,k)] = labels
        models[(method,k)] = model
scores = pd.DataFrame(rows)
scores['eligible'] = scores.smallest_fraction >= .05
display(scores.round(4))
scores.to_csv(OUT / 'model_comparison.csv',index=False)
selected = {}
for method in ['KMeans','Ward']:
    pool = scores[(scores.method==method)&scores.eligible]
    assert len(pool), 'No candidate meets the declared size constraint.'
    selected[method] = int(pool.sort_values(['silhouette','k'],ascending=[False,True]).iloc[0].k)
print('Selected cluster counts:', selected)
fig,axes=plt.subplots(1,3,figsize=(15,4))
for metric,ax in zip(['silhouette','davies_bouldin','calinski_harabasz'],axes):
    sns.lineplot(data=scores,x='k',y=metric,hue='method',marker='o',ax=ax)
    ax.set_title(metric)
showfig('04_model_selection')
fig,axes=plt.subplots(1,2,figsize=(12,4))
km=scores[scores.method=='KMeans']
axes[0].plot(km.k,km.inertia,marker='o'); axes[0].set(xlabel='k',ylabel='Inertia',title='K-means supporting elbow plot')
Z=linkage(X,method='ward')
dendrogram(Z,truncate_mode='lastp',p=20,ax=axes[1])
axes[1].set(title='Ward hierarchy (last 20 merged groups)',xlabel='Merged group / record',ylabel='Linkage distance')
showfig('05_elbow_hierarchy')''')
md('''## 6. Visualisation and comparison

PCA compresses the six scaled features into two coordinates for plotting only; the algorithms and metrics use all six dimensions. A 2D picture can hide separation or create misleading visual impressions. Cluster numbers have no intrinsic order. For readable profiles we relabel each solution from lower to higher median spending; this does not change the partition or metrics.

Adjusted Rand Index (ARI) compares two assignments of the same records, correcting for chance agreement. One indicates identical partitions up to label names; zero is chance-level agreement. Here it measures method agreement, not correctness against known labels.''')
code('''def spend_order(labels):
    med = work.groupby(pd.Series(labels,index=work.index)).TotalSpend.median().sort_values()
    mapping = {old:new for new,old in enumerate(med.index)}
    return np.array([mapping[v] for v in labels])
chosen_labels = {m:spend_order(labels_by[(m,k)]) for m,k in selected.items()}
pca=PCA(n_components=2)
coords=pca.fit_transform(X)
print('PCA explained variance:',pca.explained_variance_ratio_, '| total:',pca.explained_variance_ratio_.sum())
fig,axes=plt.subplots(1,2,figsize=(13,5))
for ax,(method,labels) in zip(axes,chosen_labels.items()):
    sns.scatterplot(x=coords[:,0],y=coords[:,1],hue=labels,palette='tab10',s=15,alpha=.6,ax=ax)
    ax.set(title=f'{method}: k={selected[method]}',xlabel='PC1',ylabel='PC2')
showfig('06_pca_clusters')
agreement=adjusted_rand_score(chosen_labels['KMeans'],chosen_labels['Ward'])
print('Cross-method ARI:',round(agreement,4))
display(pd.crosstab(pd.Series(chosen_labels['KMeans'],name='KMeans'),pd.Series(chosen_labels['Ward'],name='Ward')))
fig,axes=plt.subplots(1,2,figsize=(13,5))
for ax,(method,labels) in zip(axes,chosen_labels.items()):
    vals=silhouette_samples(X,labels)
    start=0
    for cluster in np.unique(labels):
        ordered=np.sort(vals[labels==cluster]); end=start+len(ordered)
        ax.fill_betweenx(np.arange(start,end),0,ordered,alpha=.7,label=f'Segment {cluster}')
        start=end+10
    ax.axvline(vals.mean(),color='black',linestyle='--')
    ax.set(title=f'{method} silhouette distribution',xlabel='Silhouette',ylabel='Customers grouped by segment')
    ax.legend()
    print(method,'negative silhouette fraction:',round(float((vals<0).mean()),4))
showfig('07_silhouettes')''')
md('''## 7. Stability and sensitivity

Three checks go beyond selecting the best internal score:

1. **Initialisation:** repeat K-means at the selected k with five seeds and compare with its reference assignment.
2. **Subsampling:** independently sample 80% of records five times per method, refit preprocessing and clustering on that subset, and compare with the reference assignment restricted to the same records. This tests perturbation sensitivity; it is not a held-out prediction estimate or a confidence interval.
3. **Modelling choices:** remove web visits, leave skewed inputs unlogged, and remove repeated non-ID profiles; refit at the originally selected k and compare assignments. These checks keep k fixed to isolate assignment sensitivity. They do not re-optimise every possible feature design.

We also inspect k=3 as a predeclared finer-grained alternative, without replacing the selection rule simply because more segments sound useful.''')
code('''stability=[]
for seed in [7,19,42,73,101]:
    lab=make_model('KMeans',selected['KMeans'],seed).fit_predict(X)
    stability.append({'method':'KMeans','check':'initialisation','seed':seed,
                      'ARI':adjusted_rand_score(chosen_labels['KMeans'],lab)})
for method,k in selected.items():
    for seed in [7,19,42,73,101]:
        idx=np.sort(np.random.default_rng(seed).choice(len(X),int(.8*len(X)),replace=False))
        X_sub=StandardScaler().fit_transform(transformed.iloc[idx])
        lab=make_model(method,k,seed).fit_predict(X_sub)
        stability.append({'method':method,'check':'80% subsample','seed':seed,
                          'ARI':adjusted_rand_score(chosen_labels[method][idx],lab)})
stability=pd.DataFrame(stability)
display(stability)
display(stability.groupby(['method','check']).ARI.agg(['mean','min','max']))
stability.to_csv(OUT/'stability.csv',index=False)
sens=[]
unique_mask=~df.drop(columns='ID').duplicated()
for method,k in selected.items():
    for name,frame,mask in [
        ('Without web visits',transformed.drop(columns='NumWebVisitsMonth'),np.ones(len(df),dtype=bool)),
        ('Without log transformation',raw_features,np.ones(len(df),dtype=bool)),
        ('Unique observed profiles',transformed.loc[unique_mask],unique_mask.to_numpy())]:
        alt=make_model(method,k).fit_predict(StandardScaler().fit_transform(frame))
        sens.append({'method':method,'variant':name,'rows':len(frame),
                     'ARI':adjusted_rand_score(chosen_labels[method][mask],alt)})
sensitivity=pd.DataFrame(sens)
display(sensitivity.round(4))
sensitivity.to_csv(OUT/'sensitivity.csv',index=False)
display(scores[scores.k.isin([2,3])].round(4))''')
md('''## 8. Customer profiles and contextual interpretation

Profiles use original units, not scaled values. Medians resist extremes. Income summaries exclude missing values and remain sensitive to uncertain source quality. Campaign response is a descriptive association: it was not used in clustering, but it is neither a randomised intervention nor an independent future validation. Spending is not profit, and high spending does not necessarily mean high loyalty or low churn. Recency describes days since purchase, not a verified churn label.''')
code('''profiles={}
for method,labels in chosen_labels.items():
    temp=work.assign(Segment=labels)
    profile=temp.groupby('Segment').agg(
        Customers=('ID','size'),SpendMedian=('TotalSpend','median'),SpendMean=('TotalSpend','mean'),
        PurchasesMedian=('TotalPurchases','median'),RecencyMedian=('Recency','median'),
        WebVisitsMedian=('NumWebVisitsMonth','median'),WebShareMedian=('WebShare','median'),
        CatalogShareMedian=('CatalogShare','median'),IncomeMedian=('Income','median'),
        IncomeMissing=('Income',lambda s:s.isna().sum()),AgeMedian=('AgeAtReferenceYear','median'),
        ChildrenMedian=('Children','median'),DealsMedian=('NumDealsPurchases','median'),
        ResponseRate=('Response','mean'))
    profile['CustomerPercent']=100*profile.Customers/len(work)
    profile['SpendSharePercent']=100*temp.groupby('Segment').TotalSpend.sum()/temp.TotalSpend.sum()
    profiles[method]=profile
    display(Markdown(f'### {method} profiles'))
    display(profile.round(3))
    profile.to_csv(OUT/f'{method.lower()}_profiles.csv')
    temp.groupby('Segment')[spend_cols].median().to_csv(OUT/f'{method.lower()}_product_medians.csv')
    for segment,row in profile.iterrows():
        display(Markdown(f'**Segment {segment}:** {int(row.Customers):,} customers ({row.CustomerPercent:.1f}%), '
            f'median spending {row.SpendMedian:,.0f} source currency units, median summed purchases '
            f'{row.PurchasesMedian:.0f}, median recency {row.RecencyMedian:.0f} days, '
            f'median monthly web visits {row.WebVisitsMedian:.0f}; observed latest-campaign response '
            f'{row.ResponseRate:.1%}. This is a descriptive profile, not a causal explanation.'))
fig,axes=plt.subplots(1,2,figsize=(13,4))
for ax,(method,labels) in zip(axes,chosen_labels.items()):
    z=pd.DataFrame(X,columns=features).assign(Segment=labels).groupby('Segment').mean()
    sns.heatmap(z,annot=True,fmt='.2f',center=0,cmap='vlag',ax=ax)
    ax.set_title(f'{method}: mean standardised features')
showfig('08_profile_heatmap')
fig,axes=plt.subplots(1,2,figsize=(13,4))
for ax,(method,labels) in zip(axes,chosen_labels.items()):
    med=work.assign(Segment=labels).groupby('Segment')[spend_cols].median()
    med.T.plot.bar(ax=ax); ax.set_title(f'{method}: median product spending'); ax.set_ylabel('Source currency units')
showfig('09_product_profiles')''')
md('''## 9. Evidence-based conclusions and business recommendations

The following summary is generated from the executed results. It identifies the geometrically preferred candidate and explicitly reports robustness limits. It is a starting point for your own critical explanation, rather than a claim of a uniquely correct segmentation.''')
code('''best_rows=pd.concat([scores[(scores.method==m)&(scores.k==k)] for m,k in selected.items()])
winner=best_rows.sort_values('silhouette',ascending=False).iloc[0]
preferred=winner['method']
display(Markdown(f'**Selected solutions:** K-means k={selected["KMeans"]}; Ward k={selected["Ward"]}. '
    f'Of these, **{preferred}** has the higher silhouette ({winner.silhouette:.3f}). '
    f'The two partitions have ARI **{agreement:.3f}**. These values describe the chosen feature geometry, '
    'not verified natural customer categories.'))
for method,k in selected.items():
    r=best_rows[best_rows.method==method].iloc[0]
    stable=stability[(stability.method==method)&(stability.check=='80% subsample')].ARI
    display(Markdown(f'**{method}:** silhouette {r.silhouette:.3f}, Davies–Bouldin {r.davies_bouldin:.3f}, '
        f'Calinski–Harabasz {r.calinski_harabasz:.1f}; subsampling ARI mean {stable.mean():.3f} '
        f'(range {stable.min():.3f}–{stable.max():.3f}).'))
worst=sensitivity.sort_values('ARI').iloc[0]
display(Markdown(f'**Sensitivity warning:** the lowest agreement occurs for {worst["method"]}, '
    f'variant “{worst.variant}” (ARI {worst.ARI:.3f}). Feature design and preprocessing '
    'therefore need to accompany any description of these groups.'))
p=profiles[preferred]
lo=p.SpendMedian.idxmin(); hi=p.SpendMedian.idxmax()
display(Markdown(f"""**Action 1 — test differentiated engagement.** In the preferred solution, segment {lo} has median spending {p.loc[lo,'SpendMedian']:,.0f}, versus {p.loc[hi,'SpendMedian']:,.0f} in segment {hi}. Pilot a low-cost engagement message for the lower-spending segment and a relevant product/service offer for the higher-spending segment. Randomise offer versus control within each segment; evaluate incremental conversion, margin after offer costs and opt-outs. Do not infer the optimal offer from spending alone.

**Action 2 — use observed channel profiles.** Compare web and catalogue shares and web-visit medians in the profile table before choosing delivery channels. Test whether reducing online purchase friction helps frequent browsers; record incremental purchases and customer complaints. Browsing and purchase associations do not establish why a customer did not buy.

**Action 3 — investigate recency rather than assuming churn.** Use the reported recency medians to assess whether any group warrants a small re-engagement trial. If medians are similar, there is no segment-level evidence here for targeting one group on recency alone. Obtain longitudinal purchase outcomes before building a churn programme.

**Action 4 — validate before operational rollout.** Recheck segments on a later customer cohort, examine fairness and consent, and compare against a simple spending-based segmentation. A model is worthwhile only if it improves decisions beyond that simpler baseline. K-means supports assignment of new records using frozen transformations; Ward requires a separately justified assignment or reclustering strategy.

**Overall answer.** These methods provide a reproducible segmentation of recorded purchasing behaviour and reveal measurable differences in customer profiles. Internal scores, perturbation results and sensitivity checks qualify how confidently those profiles can be used. The analysis supports marketing hypotheses and controlled pilots, not guaranteed revenue gains or a causal account of customer behaviour."""))''')
md('''### Reading the executed findings

In this dataset and feature design, the selected K-means solution separates **1,158 lower-spending customers** from **1,082 higher-spending customers**. Their median two-year product spending is **71 versus 1,067.5** in unspecified source currency units. Median summed purchase counts are **6 versus 19**. The higher-spending group accounts for **88.4% of recorded spending**, but this is not a measure of profit. The lower-spending group reports more monthly web visits (median **7 versus 4**), suggesting a browsing-versus-purchasing question worth investigating, without establishing its cause.

Median recency is **49 versus 51 days**. This provides little practical separation on recency and does not justify naming one segment inactive or at risk of churn. Latest-campaign response is **10.0% versus 20.1%**; response was excluded from clustering, but the difference remains observational and could reflect many confounders. No causal marketing lift has been estimated.

K-means has silhouette **0.322**, versus **0.304** for Ward: a modest advantage, not evidence of perfectly separated groups. K-means also has lower Davies–Bouldin and higher Calinski–Harabasz values at the selected k. Its mean subsampling ARI is **0.986**, compared with **0.747** for Ward. This favours K-means for a reproducible operational prototype. Cross-method ARI is **0.602**, indicating substantial disagreement about some customers despite both methods selecting two groups; boundaries should not be treated as immutable facts.

K-means remains identical on the retained unique profiles after removing repeated non-ID records (ARI **1.000**), whereas Ward changes (ARI **0.741**). K-means assignments also change when web visits are removed (ARI **0.686**) or logging is omitted (ARI **0.735**). Ward is particularly sensitive to omitting logging (ARI **0.436**). Robustness to resampling therefore does not imply robustness to the analyst's feature definition.

The k=3 alternatives have lower silhouette scores (**0.273** for K-means, **0.231** for Ward), so a more detailed segmentation is not supported by the declared primary criterion. The two-group result is broad and strongly related to spending; it might add little beyond a simpler spending-based rule. A future experiment should compare the clustering-based campaign with such a simple baseline before spending resources on deployment. Neither the separation nor its business value has been validated on a later cohort.

These figures describe the supplied file and recorded execution. If the source or modelling choices change, rerun the analysis and update this interpretation.''')
md('''## 10. Export results and execution checks

Customer assignments contain source IDs and should remain local. The manifest records the input fingerprint and software versions. All plots above are also saved as PNG files, and profile/evaluation tables as CSV files. For the assessment report, capture readable notebook code-and-output screenshots in the relevant sections; exported plots alone do not fulfil the code screenshot requirement.''')
code('''assignments=work[['ID']].copy()
for method,lab in chosen_labels.items(): assignments[f'{method}_Segment']=lab
assert len(assignments)==len(df) and assignments.ID.is_unique
assert all(len(np.unique(v))==selected[m] for m,v in chosen_labels.items())
assert np.isfinite(scores[['silhouette','davies_bouldin','calinski_harabasz']]).all().all()
assignments.to_csv(OUT/'customer_assignments.csv',index=False)
manifest={'source_url':'https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis',
          'source_sha256':source_hash,'rows':len(df),'features':features,'log_features':log_cols,
          'seed':SEED,'selected_k':selected,'preferred_by_silhouette':preferred,
          'cross_method_ari':agreement,'python':platform.python_version(),
          'pandas':pd.__version__,'sklearn':sklearn.__version__,
          'executed_at_utc':datetime.now(timezone.utc).isoformat()}
(OUT/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Checks passed. Outputs:',OUT)
display(pd.DataFrame({'file':[p.name for p in sorted(OUT.iterdir()) if p.is_file()]}))''')
md('''## References and further reading

- Patel, A. (2021). *Customer personality analysis* [Data set]. Kaggle. https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis
- scikit-learn developers. (n.d.). *Clustering*. In *scikit-learn documentation*. https://scikit-learn.org/stable/modules/clustering.html
- scikit-learn developers. (n.d.). *silhouette_score*. In *scikit-learn documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html
- scikit-learn developers. (n.d.). *adjusted_rand_score*. In *scikit-learn documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html

The dataset publication year is based on the publisher listing. For the final report, verify APA 7 formatting, record the documentation version/access date as appropriate, and add original methodological research you have read. Explain the results in your own words and follow the module's AI-use declaration requirements.''')
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python (MLDM shared .venv)','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.13'}})
nbf.write(nb,ROOT/'01_clustering.ipynb')
print('Built',ROOT/'01_clustering.ipynb')
import runpy
runpy.run_path(str(ROOT / 'scripts/rewrite_clustering_markdown.py'), run_name='__main__')
