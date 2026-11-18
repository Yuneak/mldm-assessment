"""Build Task 2 with simple aims before code and result notes after it."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []
def md(text): cells.append(nbf.v4.new_markdown_cell(text.strip()))
def block(title, aim, source, key):
    md(title + '\n\n' + aim)
    cells.append(nbf.v4.new_code_cell(source.strip()))
    note = nbf.v4.new_markdown_cell('The observations for this step will be added after execution.')
    note.metadata['classification_result'] = key
    cells.append(note)

md('''# Classifying online shopping sessions
## Task 2 — Classification analysis

**Research question:** How well can logistic regression and random forest distinguish sessions that end in a purchase from sessions that do not, without using PageValues, and what trade-offs appear when identifying purchasers?

My aim is to compare two classifiers using recorded browsing behaviour. Unlike clustering, this task has a known outcome: `Revenue` tells me whether a purchase occurred. I use 1 for purchase and 0 for no purchase.

I treat this as a retrospective analysis of completed sessions. Some recorded measures may only be fully known at the end of a session, so this experiment does not establish a working real-time prediction system. A successful purchase prediction also does not prove that an offer would change the customer's behaviour.''')
block('## Dataset Collection',
'''I collect the original dataset directly from UCI and keep it in `data/classification/`. The code reuses a checked local CSV, restores it from the saved ZIP if needed, or downloads it when neither is available. This keeps the notebook portable without requiring a manually copied dataset. The first download needs internet access, while later runs can use the local files.''',
(ROOT/'scripts/collect_classification_dataset.py').read_text(encoding='utf-8'), 'collection')
block('## 1. Setup and reproducibility',
'''I prepare the libraries, random seed and output folder. I use the shared project environment and save this task's results in `outputs/classification/`. Fixed seeds make the split and model experiments repeatable, although results may differ slightly across software versions.''',
'''import sys, json, hashlib, platform
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, average_precision_score, roc_auc_score, brier_score_loss,
    confusion_matrix, classification_report, PrecisionRecallDisplay, RocCurveDisplay)
from sklearn.calibration import CalibrationDisplay
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits
from IPython.display import display

thread_limit = threadpool_limits(limits=1)
SEED = 42
OUT = ROOT/'outputs'/'classification'
OUT.mkdir(parents=True,exist_ok=True)
sns.set_theme(style='whitegrid')
plt.rcParams['figure.dpi'] = 110
def showfig(name):
    plt.tight_layout()
    plt.savefig(OUT/f'{name}.png',dpi=170,bbox_inches='tight')
    plt.show()
notes = {'collection':f'I {collection_status[0].lower()+collection_status[1:]} The checked file contains {record_count:,} sessions and is stored in data/classification/.'}
print('Python:',sys.executable)
print('Versions:',platform.python_version(),pd.__version__,sklearn.__version__)
print('Outputs:',OUT)
notes['setup']='The environment information identifies the interpreter and library versions used for this run. All task outputs use the project folder rather than a hard-coded user directory.' ''', 'setup')
block('## 2. Dataset description and data quality',
'''I use [Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset), published by Sakar and Kastro in 2018 under CC BY 4.0. UCI describes sessions collected over one year, with each session belonging to a different user. The features include page counts, time spent on page categories, rates, visitor type and technical categories.

I first check the file structure, missing values, repeated rows and target labels. Identical records may describe different users, so I do not automatically delete them. Instead, I keep identical feature patterns together when splitting the data. I avoid examining test-set relationships to guide model design.''',
'''df = pd.read_csv(DATA_FILE)
assert df.shape[1] == 18 and 'Revenue' in df
source_hash = hashlib.sha256(DATA_FILE.read_bytes()).hexdigest()
target_map = {'true':1,'false':0}
y = df.Revenue.astype(str).str.lower().map(target_map)
assert y.notna().all(), 'Unexpected Revenue labels.'
y = y.astype(int)
quality = pd.DataFrame({'dtype':df.dtypes.astype(str),'missing':df.isna().sum(),'unique':df.nunique()})
print('Rows and columns:',df.shape)
print('Exact repeated rows:',df.duplicated().sum())
print('Purchase labels:',y.value_counts().sort_index().to_dict())
display(df.head())
display(quality)
quality.to_csv(OUT/'data_quality.csv')
notes['quality'] = (f'The source contains {len(df):,} sessions and 18 columns: 17 possible predictors and the purchase outcome. '
    f'There are {int(df.isna().sum().sum())} missing values and {int(df.duplicated().sum())} repeated rows after their first occurrence. '
    f'Purchases account for {y.mean():.1%} of sessions ({int(y.sum()):,}), so the classes are unbalanced. '
    'These checks describe file quality; they do not establish that every measurement is reliable or representative.')''', 'quality')
block('## 3. Feature choices and separate data splits',
'''I exclude `PageValues` from the main models because UCI defines it using transaction-related page value. I cannot verify whether its recorded value would have been available before the outcome. Excluding it reduces this concern, but does not make all remaining features suitable for real-time use. I examine it later as a separate validation-only sensitivity check.

I reserve approximately 60% of sessions for training, 20% for validation and 20% for a final test. Training is used for fitting and cross-validation. Validation is used to choose score thresholds. The test set is kept out of those decisions.

I group identical values of the 16 main predictors into the same split, even when their outcome labels differ. This prevents the same feature pattern appearing in both training and evaluation. The group-aware split aims to preserve the purchase balance, although exact percentages can differ. It is not a chronological split, so it cannot establish future-period performance.''',
'''features = [c for c in df.columns if c not in ['Revenue','PageValues']]
categorical = ['Month','OperatingSystems','Browser','Region','TrafficType','VisitorType','Weekend']
log_numeric = ['Administrative','Administrative_Duration','Informational','Informational_Duration',
               'ProductRelated','ProductRelated_Duration']
other_numeric = ['BounceRates','ExitRates','SpecialDay']
assert set(features) == set(categorical+log_numeric+other_numeric)
X = df[features].copy()
for col in categorical:
    X[col] = X[col].astype(str)
assert (X[log_numeric+other_numeric] >= 0).all().all()
groups = pd.util.hash_pandas_object(X,index=False).to_numpy()
splitter = StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
folds = [held_out for _,held_out in splitter.split(X,y,groups)]
test_idx, val_idx = folds[0], folds[1]
train_idx = np.sort(np.concatenate(folds[2:]))
X_train,X_val,X_test = X.iloc[train_idx],X.iloc[val_idx],X.iloc[test_idx]
y_train,y_val,y_test = y.iloc[train_idx],y.iloc[val_idx],y.iloc[test_idx]
g_train,g_val,g_test = groups[train_idx],groups[val_idx],groups[test_idx]
assert not (set(g_train)&set(g_val) or set(g_train)&set(g_test) or set(g_val)&set(g_test))
assert len(train_idx)+len(val_idx)+len(test_idx) == len(df)
split_table = pd.DataFrame([{'split':name,'sessions':len(labels),'purchases':int(labels.sum()),
                            'purchase_rate':labels.mean()} for name,labels in
                           [('training',y_train),('validation',y_val),('test',y_test)]]).set_index('split')
display(split_table)
split_table.to_csv(OUT/'split_summary.csv')
assignment = pd.Series('training',index=df.index)
assignment.iloc[val_idx]='validation'; assignment.iloc[test_idx]='test'
pd.DataFrame({'source_row':df.index,'split':assignment,'feature_group':groups}).to_csv(OUT/'data_splits.csv',index=False)
notes['splits'] = ('The three splits share no identical main-feature groups. '
    + '; '.join(f'{name}: {int(row.sessions):,} sessions, {row.purchase_rate:.1%} purchases' for name,row in split_table.iterrows())
    + '. I keep repeated source records rather than assuming they are errors. Their weighting and the lack of full timestamps remain limitations.')''', 'splits')
block('## 4. Exploratory analysis and ethical considerations',
'''I examine the training set to understand imbalance, numerical distributions and visitor patterns. I retain large non-negative session values because long sessions are not automatically errors. I use logarithms later to reduce the influence of large counts and durations on logistic regression.

The data describes browsing behaviour and includes region and technical categories. These can act as proxies for differences in access or circumstances. I do not infer personal motives from them. A retrospective model could help prioritise investigation, but it should not automatically determine pricing, service quality or access to offers. Consent, data minimisation and checks on different customer groups would be needed before operational use.''',
'''train_view = X_train.copy()
train_view['Purchase'] = y_train
display(train_view[log_numeric+other_numeric].describe().T)
visitor_summary = train_view.groupby('VisitorType').Purchase.agg(['size','mean']).rename(columns={'size':'sessions','mean':'purchase_rate'})
display(visitor_summary)
visitor_summary.to_csv(OUT/'training_visitor_summary.csv')
fig,axes=plt.subplots(1,3,figsize=(15,4))
sns.countplot(x=y_train.map({0:'No purchase',1:'Purchase'}),ax=axes[0]); axes[0].set_title('Training outcome counts')
sns.histplot(data=train_view,x='ProductRelated',hue='Purchase',bins=40,element='step',ax=axes[1]); axes[1].set_title('Product-page counts; training only')
visitor_summary.purchase_rate.plot.bar(ax=axes[2]); axes[2].set(title='Training purchase rate by visitor type',ylabel='Purchase proportion')
showfig('01_training_eda')
fig,ax=plt.subplots(figsize=(10,7))
sns.heatmap(train_view[log_numeric+other_numeric].corr(),cmap='vlag',center=0,ax=ax)
ax.set_title('Training numerical-feature correlations')
showfig('02_training_correlations')
notes['eda'] = (f'The training purchase rate is {y_train.mean():.1%}. An always-no-purchase rule would therefore achieve '
    f'{1-y_train.mean():.1%} training accuracy while finding no purchasers. '
    'The page-count histogram contains a long upper tail, so I avoid treating the largest sessions as typical. '
    'Counts and their related durations can be correlated, which may make individual feature effects harder to separate. '
    'Visitor purchase rates describe associations in the training data, not the effect of changing visitor type. Smaller groups give less reliable comparisons.')''', 'eda')
block('## 5. Preprocessing without data leakage',
'''I treat operating system, browser, region and traffic codes as categories rather than numerical rankings. One-hot encoding creates separate indicator columns, so a browser code of 4 is not treated as twice a browser code of 2. Unknown categories can be handled without stopping prediction.

I log-transform the six page-count and duration features, then standardise numerical features. The random forest does not require standardisation, but using the same preparation makes the comparison simpler. Missing-value handling is included for completeness even though the current source has no missing entries.

I place all preparation inside a pipeline. During cross-validation, each training fold learns its own imputation, scaling and categories. Validation and test values do not set those parameters. I do not oversample the whole dataset; instead, I compare class-weight settings during training.''',
'''def make_preprocessor(include_pagevalues=False):
    log_columns = log_numeric + (['PageValues'] if include_pagevalues else [])
    logged = Pipeline([('impute',SimpleImputer(strategy='median')),
                       ('log',FunctionTransformer(np.log1p,feature_names_out='one-to-one')),
                       ('scale',StandardScaler())])
    numeric = Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())])
    categories = Pipeline([('impute',SimpleImputer(strategy='most_frequent')),
                           ('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))])
    return ColumnTransformer([('logged',logged,log_columns),('numeric',numeric,other_numeric),
                              ('category',categories,categorical)])
preview = make_preprocessor()
prepared_train = preview.fit_transform(X_train)
assert np.isfinite(prepared_train).all()
print('Training input shape:',X_train.shape)
print('Prepared training shape:',prepared_train.shape)
display(pd.DataFrame(prepared_train,columns=preview.get_feature_names_out()).head())
notes['preprocessing'] = (f'The {len(features)} original predictors become {prepared_train.shape[1]} prepared columns in the training preview. '
    'The increase comes from categorical indicators. All prepared values are finite. This preview uses training data only; '
    'the actual model pipelines repeat fitting within each cross-validation fold rather than reusing the preview transformer.')''', 'preprocessing')
block('## 6. Model training and parameter comparison',
'''I compare logistic regression with random forest. Logistic regression learns an additive relationship between prepared features and the log-odds of purchase. It is relatively simple, but can miss complex interactions. Random forest combines many decision trees and can capture nonlinear patterns, although it is less direct to explain and can overfit.

I compare six logistic-regression settings using C values of 0.1, 1 and 10, with and without balanced class weights. Smaller C means stronger regularisation. For random forest, I compare eight settings using maximum depth 8 or unrestricted, minimum leaf size 2 or 8, and the same two weight choices. I keep 150 trees per forest and use a fixed seed.

I use three group-aware cross-validation folds within training. My main selection measure is average precision (AP), which summarises the precision–recall ranking across score cut-offs and is useful for the minority purchase class. It is not the same as accuracy or precision at one threshold. I select the model family using its best training cross-validation AP, before inspecting final test performance. A majority-class dummy provides a simple reference.''',
'''cv = StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED)
for a,b in cv.split(X_train,y_train,g_train):
    assert not set(g_train[a]) & set(g_train[b])
specifications = {
    'LogisticRegression':(LogisticRegression(max_iter=2000,random_state=SEED),
                          {'model__C':[.1,1,10],'model__class_weight':[None,'balanced']}),
    'RandomForest':(RandomForestClassifier(n_estimators=150,random_state=SEED,n_jobs=1),
                    {'model__max_depth':[8,None],'model__min_samples_leaf':[2,8],
                     'model__class_weight':[None,'balanced']})}
searches = {}; cv_tables=[]
for name,(estimator,grid) in specifications.items():
    pipe=Pipeline([('prepare',make_preprocessor()),('model',estimator)])
    search=GridSearchCV(pipe,grid,scoring='average_precision',cv=cv,n_jobs=1,error_score='raise',return_train_score=True)
    search.fit(X_train,y_train,groups=g_train)
    searches[name]=search
    table=pd.DataFrame(search.cv_results_)
    table['method']=name
    cv_tables.append(table[['method','params','mean_test_score','std_test_score','mean_train_score','rank_test_score']])
    print(name,'best CV AP:',round(search.best_score_,4),'parameters:',search.best_params_)
cv_results=pd.concat(cv_tables,ignore_index=True)
display(cv_results.sort_values(['method','rank_test_score']))
cv_results.to_csv(OUT/'cross_validation_results.csv',index=False)
preferred=max(searches,key=lambda name:searches[name].best_score_)
best_models={name:search.best_estimator_ for name,search in searches.items()}
dummy=DummyClassifier(strategy='most_frequent').fit(X_train,y_train)
print('Preferred family from training CV:',preferred)
notes['training'] = ('The best mean cross-validation AP values are '
    + ', '.join(f'{name}: {search.best_score_:.3f}' for name,search in searches.items())
    + f'. I select {preferred} using this training-only comparison. '
    'The displayed standard deviations describe variation across three folds, not confidence intervals. '
    'Training scores above cross-validation scores can indicate optimism on the fitted records; the final test remains unused at this stage.')''', 'training')
block('## 7. Validation and score thresholds',
'''A classifier gives a purchase score, but a decision needs a cut-off. I first compare scores at 0.5, then choose a threshold for each method using validation F1. F1 balances precision and recall equally; that is a declared compromise because the business has not supplied error costs.

Precision asks how many flagged sessions actually purchased. Recall asks how many actual purchasers were found. Lower thresholds tend to find more purchasers while flagging more non-purchasers. I keep the family chosen by training CV and use validation only to choose the cut-offs. This avoids selecting the winner from final test results.''',
'''def evaluate(labels,prob,threshold):
    pred=(np.asarray(prob)>=threshold).astype(int)
    return {'accuracy':accuracy_score(labels,pred),'balanced_accuracy':balanced_accuracy_score(labels,pred),
            'precision':precision_score(labels,pred,zero_division=0),'recall':recall_score(labels,pred,zero_division=0),
            'f1':f1_score(labels,pred,zero_division=0),'average_precision':average_precision_score(labels,prob),
            'roc_auc':roc_auc_score(labels,prob),'brier':brier_score_loss(labels,prob)}
thresholds={}; validation_rows=[]; threshold_rows=[]
for name,model in best_models.items():
    prob=model.predict_proba(X_val)[:,1]
    for threshold in np.linspace(.05,.80,76):
        metrics=evaluate(y_val,prob,float(threshold))
        threshold_rows.append({'method':name,'threshold':float(threshold),**metrics})
    candidates=pd.DataFrame(threshold_rows)
    candidates=candidates[candidates.method==name]
    chosen=candidates.sort_values(['f1','precision','threshold'],ascending=[False,False,False]).iloc[0]
    thresholds[name]=float(chosen.threshold)
    for label,t in [('default',.5),('validation F1',thresholds[name])]:
        validation_rows.append({'method':name,'rule':label,'threshold':t,**evaluate(y_val,prob,t)})
validation_results=pd.DataFrame(validation_rows)
display(validation_results.round(4))
validation_results.to_csv(OUT/'validation_results.csv',index=False)
threshold_results=pd.DataFrame(threshold_rows)
threshold_results.to_csv(OUT/'validation_thresholds.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(13,4))
for ax,(name,_) in zip(axes,best_models.items()):
    table=threshold_results[threshold_results.method==name]
    for metric in ['precision','recall','f1']:
        ax.plot(table.threshold,table[metric],label=metric)
    ax.axvline(thresholds[name],color='black',linestyle='--')
    ax.set(title=name,xlabel='Score threshold',ylabel='Validation score',ylim=(0,1)); ax.legend()
showfig('03_validation_thresholds')
notes['validation'] = ('Validation chooses thresholds of '
    + ', '.join(f'{thresholds[name]:.2f} for {name}' for name in thresholds)
    + '. The charts show the precision–recall trade-off rather than a universally correct cut-off. '
    'The chosen thresholds maximise F1 only among the tested validation cut-offs. Validation F1 is optimistic because it helped choose these values; '
    'I use the separate test set for final reporting. A different business objective could justify different thresholds.')''', 'validation')
block('## 8. PageValues sensitivity check',
'''I now assess how much including PageValues changes validation performance. I reuse each model's chosen parameters, add PageValues to the preparation pipeline, fit on training and evaluate on validation. I do not use this check to replace the main models or retune the final thresholds.

This is a timing-risk investigation, not proof of leakage. If performance rises, PageValues is informative, but I still need evidence that its recorded value would be available at the intended prediction time. A strong result with an outcome-related feature is not automatically a deployable prediction result.''',
'''page_rows=[]
for name,model in best_models.items():
    augmented=Pipeline([('prepare',make_preprocessor(include_pagevalues=True)),
                        ('model',clone(model.named_steps['model']))])
    train_aug=X_train.assign(PageValues=df.loc[X_train.index,'PageValues'])
    val_aug=X_val.assign(PageValues=df.loc[X_val.index,'PageValues'])
    augmented.fit(train_aug,y_train)
    base_prob=model.predict_proba(X_val)[:,1]
    aug_prob=augmented.predict_proba(val_aug)[:,1]
    for variant,prob in [('Main: without PageValues',base_prob),('Sensitivity: with PageValues',aug_prob)]:
        page_rows.append({'method':name,'variant':variant,'validation_AP':average_precision_score(y_val,prob),
                          'validation_ROC_AUC':roc_auc_score(y_val,prob)})
page_results=pd.DataFrame(page_rows)
display(page_results.round(4))
page_results.to_csv(OUT/'pagevalues_sensitivity.csv',index=False)
changes=[]
for name in best_models:
    sub=page_results[page_results.method==name]
    changes.append(f'{name}: AP {sub.iloc[0].validation_AP:.3f} without versus {sub.iloc[1].validation_AP:.3f} with PageValues')
notes['pagevalues'] = ('The validation comparison is '+ '; '.join(changes)
    + '. These differences show the feature matters, not that its timing is safe. '
    'I keep the main analysis without PageValues. All remaining session summaries still need a collection-time audit before any early-session deployment.')''', 'pagevalues')
block('## 9. Final test evaluation and reliability',
'''I now evaluate both already-selected models on the reserved test set. I report the default 0.5 rule as well as the threshold chosen on validation. The preferred family and cut-offs are fixed before this step; I do not change them after seeing these scores.

I report accuracy, balanced accuracy, precision, recall, F1, AP and ROC AUC. Balanced accuracy gives equal weight to sensitivity for each class. ROC AUC measures ranking across thresholds but can look encouraging even when many purchase alerts are false. AP focuses on the precision–recall ranking. Brier score measures squared error in the predicted probabilities, with lower values preferred; it does not establish perfect calibration.

The confusion matrices show actual numbers of correct decisions, missed purchasers and false alerts. I also show calibration plots and approximate bootstrap ranges for the preferred model, resampling feature groups so repeated patterns stay together. These ranges describe test-sample uncertainty for this fixed model, not future drift or all possible training samples.''',
'''test_rows=[]; test_probabilities={}
for name,model in best_models.items():
    prob=model.predict_proba(X_test)[:,1]
    test_probabilities[name]=prob
    for rule,t in [('default',.5),('validation F1',thresholds[name])]:
        test_rows.append({'method':name,'rule':rule,'threshold':t,**evaluate(y_test,prob,t)})
dummy_prob=dummy.predict_proba(X_test)[:,1]
test_rows.append({'method':'Always no purchase','rule':'default','threshold':.5,**evaluate(y_test,dummy_prob,.5)})
test_results=pd.DataFrame(test_rows)
display(test_results.round(4))
test_results.to_csv(OUT/'test_results.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(11,4))
for ax,(name,prob) in zip(axes,test_probabilities.items()):
    cm=confusion_matrix(y_test,prob>=thresholds[name],labels=[0,1])
    sns.heatmap(cm,annot=True,fmt='d',cbar=False,ax=ax,xticklabels=['No purchase','Purchase'],yticklabels=['No purchase','Purchase'])
    ax.set(title=f'{name}: threshold {thresholds[name]:.2f}',xlabel='Predicted',ylabel='Actual')
    print(name,'classification report at validation-selected threshold:')
    print(classification_report(y_test,prob>=thresholds[name],target_names=['No purchase','Purchase'],zero_division=0))
showfig('04_test_confusion_matrices')
fig,axes=plt.subplots(1,2,figsize=(12,4))
for name,prob in test_probabilities.items():
    PrecisionRecallDisplay.from_predictions(y_test,prob,name=name,ax=axes[0])
    RocCurveDisplay.from_predictions(y_test,prob,name=name,ax=axes[1])
axes[0].axhline(y_test.mean(),color='grey',linestyle='--',label='Test purchase prevalence')
axes[0].set_title('Test precision–recall curves'); axes[0].legend()
axes[1].plot([0,1],[0,1],color='grey',linestyle='--'); axes[1].set_title('Test ROC curves')
showfig('05_test_ranking_curves')
fig,ax=plt.subplots(figsize=(6,5))
for name,prob in test_probabilities.items():
    CalibrationDisplay.from_predictions(y_test,prob,n_bins=6,strategy='quantile',name=name,ax=ax)
ax.set_title('Test calibration: predicted scores versus observed rates')
showfig('06_test_calibration')
rng=np.random.default_rng(SEED)
group_rows=[np.flatnonzero(g_test==g) for g in np.unique(g_test)]
bootstrap=[]
preferred_prob=test_probabilities[preferred]
for _ in range(200):
    idx=np.concatenate([group_rows[j] for j in rng.integers(0,len(group_rows),len(group_rows))])
    if y_test.iloc[idx].nunique()<2:
        continue
    bootstrap.append({'AP':average_precision_score(y_test.iloc[idx],preferred_prob[idx]),
                      'F1':f1_score(y_test.iloc[idx],preferred_prob[idx]>=thresholds[preferred],zero_division=0)})
intervals=pd.DataFrame(bootstrap).quantile([.025,.975]).T
intervals.columns=['lower_2.5_percent','upper_97.5_percent']
display(intervals)
intervals.to_csv(OUT/'test_bootstrap_intervals.csv')
main=test_results[(test_results.method==preferred)&(test_results.rule=='validation F1')].iloc[0]
tn,fp,fn,tp=confusion_matrix(y_test,preferred_prob>=thresholds[preferred],labels=[0,1]).ravel()
notes['test'] = (f'The training-selected {preferred} achieves test AP {main.average_precision:.3f}, precision {main.precision:.3f}, '
    f'recall {main.recall:.3f} and F1 {main.f1:.3f} at threshold {thresholds[preferred]:.2f}. '
    f'It correctly flags {tp} purchasers, misses {fn}, and flags {fp} non-purchasers. '
    f'The always-no-purchase reference achieves {1-y_test.mean():.1%} accuracy but zero purchase recall and F1. '
    f'The preferred model has an approximate group-bootstrap AP range of {intervals.loc["AP"].iloc[0]:.3f}–{intervals.loc["AP"].iloc[1]:.3f}. '
    'The calibration curve compares predicted scores with observed purchase rates: departures from the diagonal indicate imperfect calibration. '
    'Neither ranking scores nor these uncertainty ranges establish performance on a future website or time period.')''', 'test')
block('## 10. Interpreting the model and business value',
'''I use validation-set permutation importance to examine which original inputs the preferred model relies on. I shuffle one column at a time and measure the fall in AP. A larger fall means that the model depends more on that column under this check. Correlated features can substitute for one another, so a small value does not prove a variable is unimportant in every sense.

I also inspect validation recall and false-positive rates by visitor type. This is a limited error check, not a complete fairness audit. The dataset does not provide enough sensitive attributes or collection context to establish that decisions would be fair.

Potential business uses include investigating sessions associated with purchases and prioritising a small assistance trial. I would compare any intervention with a randomised control and measure additional purchases, costs, margin and opt-outs. Purchase likelihood is not the same as the likelihood that an offer will persuade someone.''',
'''importance=permutation_importance(best_models[preferred],X_val,y_val,scoring='average_precision',
                                 n_repeats=5,random_state=SEED,n_jobs=1)
importance_table=pd.DataFrame({'feature':features,'AP_drop_mean':importance.importances_mean,
                              'AP_drop_std':importance.importances_std}).sort_values('AP_drop_mean',ascending=False)
display(importance_table)
importance_table.to_csv(OUT/'validation_permutation_importance.csv',index=False)
fig,ax=plt.subplots(figsize=(9,5))
top=importance_table.head(10).sort_values('AP_drop_mean')
ax.barh(top.feature,top.AP_drop_mean,xerr=top.AP_drop_std)
ax.set(title=f'{preferred}: validation permutation importance',xlabel='Fall in average precision after shuffling')
showfig('07_validation_importance')
val_prob=best_models[preferred].predict_proba(X_val)[:,1]
val_pred=(val_prob>=thresholds[preferred]).astype(int)
group_errors=[]
for visitor in sorted(X_val.VisitorType.unique()):
    mask=(X_val.VisitorType==visitor).to_numpy()
    actual=y_val.to_numpy()[mask]; predicted=val_pred[mask]
    tn_g,fp_g,fn_g,tp_g=confusion_matrix(actual,predicted,labels=[0,1]).ravel()
    group_errors.append({'visitor_type':visitor,'sessions':int(mask.sum()),'purchases':int(actual.sum()),
                         'recall':tp_g/(tp_g+fn_g) if tp_g+fn_g else np.nan,
                         'false_positive_rate':fp_g/(fp_g+tn_g) if fp_g+tn_g else np.nan})
group_errors=pd.DataFrame(group_errors)
display(group_errors)
group_errors.to_csv(OUT/'validation_visitor_errors.csv',index=False)
top_features=', '.join(importance_table.head(3).feature)
notes['interpretation'] = (f'The largest validation AP drops occur for {top_features}. These are model-dependence results, not causal effects. '
    'The error table shows how results differ across visitor categories; small groups need particular caution and a missing rate means there were no applicable cases. '
    'I would test assistance rather than automatically issue discounts, because some predicted purchasers would buy without an offer. '
    'A later-period evaluation and an audit of when each input becomes available are necessary before deployment.')''', 'interpretation')
block('## 11. Conclusions and saved results',
'''My conclusion combines the training comparison, held-out test scores and practical limitations. I save the split assignments, evaluation tables, validation checks and test predictions so the reported results can be traced back to this run.

The test predictions include source row numbers for local checking, not personal identities. No model is deployed. The saved results support a reproducible retrospective comparison and a proposal for further testing.''',
'''prediction_table=pd.DataFrame({'source_row':X_test.index,'actual_purchase':y_test.to_numpy()})
for name,prob in test_probabilities.items():
    prediction_table[name+'_score']=prob
    prediction_table[name+'_prediction']=(prob>=thresholds[name]).astype(int)
prediction_table.to_csv(OUT/'test_predictions.csv',index=False)
assert len(prediction_table)==len(X_test) and prediction_table.source_row.is_unique
assert all(np.isfinite(p).all() for p in test_probabilities.values())
assert not any('PageValues' in m.named_steps['prepare'].feature_names_in_ for m in best_models.values())
manifest={'source_url':SOURCE_URL,'download_url':DOWNLOAD_URL,'source_sha256':source_hash,
          'source_rows':len(df),'main_features':features,'excluded_feature':'PageValues',
          'preferred_from_training_cv':preferred,'thresholds_from_validation':thresholds,'seed':SEED,
          'best_parameters':{name:search.best_params_ for name,search in searches.items()},
          'split_method':'Five stratified group folds: 3 training, 1 validation, 1 test',
          'group_definition':'Identical values of the 16 main predictors',
          'python':platform.python_version(),'pandas':pd.__version__,'sklearn':sklearn.__version__,
          'executed_at_utc':datetime.now(timezone.utc).isoformat()}
(OUT/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
notes['conclusion'] = (f'I select {preferred} using training cross-validation, with its threshold chosen separately on validation. '
    f'Its final test AP is {main.average_precision:.3f} and F1 is {main.f1:.3f}. '
    'The results show useful retrospective discrimination beyond the majority reference, but errors remain and the choice of threshold changes who is flagged. '
    'I cannot claim real-time readiness, reliable future-period performance or increased revenue from this experiment. '
    'My next steps would be a time-of-availability audit, later-period testing, broader fairness checks and a controlled business trial. '
    'All final checks pass and the result files are saved under outputs/classification/.')
(OUT/'explanation_notes.json').write_text(json.dumps(notes,indent=2),encoding='utf-8')
print('Checks passed. Preferred family:',preferred)
print('Saved outputs:',OUT)
display(pd.DataFrame({'file':[p.name for p in sorted(OUT.iterdir()) if p.is_file()]}))''', 'conclusion')
md('''## References

- Sakar, C., & Kastro, Y. (2018). *Online shoppers purchasing intention dataset* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q
- Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications, 31*, 6893–6908. https://doi.org/10.1007/s00521-018-3523-0
- scikit-learn developers. (n.d.). *Metrics and scoring: Quantifying the quality of predictions*. https://scikit-learn.org/stable/modules/model_evaluation.html
- scikit-learn developers. (n.d.). *Common pitfalls and recommended practices*. https://scikit-learn.org/stable/common_pitfalls.html
- scikit-learn developers. (n.d.). *StratifiedGroupKFold*. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html

I use the UCI documentation for the dataset description and measurement limitations, and the scikit-learn documentation for evaluation and pipeline behaviour. The linked study provides the original application context; my two models and experimental design are different from that study.''')
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python (MLDM shared .venv)',
    'language':'python','name':'python3'},'language_info':{'name':'python','version':'3.13'}})
for cell in cells:
    if cell.cell_type == 'code':
        compile(cell.source, 'classification_cell', 'exec')
nbf.write(nb,ROOT/'02_classification.ipynb')
print('Built classification notebook.')
