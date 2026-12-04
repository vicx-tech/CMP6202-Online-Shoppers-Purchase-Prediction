"""Reproducible purchase-intention experiment. Run from this directory."""
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, ConfusionMatrixDisplay
from sklearn.inspection import permutation_importance
out=Path('results'); out.mkdir(exist_ok=True)
p=Path('online_shoppers_intention.csv')
if p.exists(): df=pd.read_csv(p)
else:
    from ucimlrepo import fetch_ucirepo
    ds=fetch_ucirepo(id=468)
    df=pd.concat([ds.data.features,ds.data.targets],axis=1)
y=df.Revenue.astype(str).str.lower().map({'true':1,'false':0,'1':1,'0':0,'1.0':1,'0.0':0})
assert y.notna().all(), 'Unexpected target values'
df=df.assign(Revenue=y.astype(int))
print('Raw shape',df.shape,'Missing',df.isna().sum(),'Repeated rows',df.duplicated().sum())
# Retain separate sessions only when their observed feature vectors differ.
# Conflicting target labels for identical predictors are removed as ambiguous.
features=[c for c in df.columns if c not in ['Revenue','PageValues']]
# Exclude transaction-related PageValues from primary analysis.
conflicts=df.groupby(features,dropna=False).Revenue.transform('nunique')>1
df=df.loc[~conflicts].drop_duplicates(subset=features)
sample,_=train_test_split(df,train_size=5000,stratify=df.Revenue,random_state=42)
X=sample[features]; y=sample.Revenue
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
train=Xtr.assign(Revenue=ytr)
train.describe(include='all').to_csv(out/'training_summary.csv')
train.isna().sum().to_csv(out/'missing.csv')
for c in ['Revenue','VisitorType','Month','Weekend']:
    if c=='Revenue': ax=train[c].value_counts().sort_index().plot.bar()
    else: ax=train.groupby(c).Revenue.mean().plot.bar()
    ax.set(title=f'Training data: {c}',ylabel='Sessions' if c=='Revenue' else 'Purchase proportion',xlabel=c)
    plt.tight_layout(); plt.savefig(out/f'{c}.png',dpi=160); plt.close()
for c in ['ProductRelated_Duration','ExitRates','BounceRates']:
    ax=train.boxplot(column=c,by='Revenue'); ax.set_title(c+' by purchase outcome'); plt.suptitle(''); plt.tight_layout(); plt.savefig(out/f'{c}.png',dpi=160); plt.close()
cat=['Month','OperatingSystems','Browser','Region','TrafficType','VisitorType','Weekend']
num=[c for c in X.columns if c not in cat]
ax=train[num+['Revenue']].corr(method='spearman'); ax.to_csv(out/'correlation.csv')
fig,axis=plt.subplots(figsize=(9,7)); im=axis.imshow(ax,vmin=-1,vmax=1,cmap='coolwarm'); axis.set_xticks(range(len(ax)),ax.columns,rotation=90); axis.set_yticks(range(len(ax)),ax.columns); fig.colorbar(im); fig.tight_layout(); fig.savefig(out/'correlation.png',dpi=160); plt.close(fig)
pre=ColumnTransformer([('num',Pipeline([('fill',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('fill',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),cat)])
models={'Dummy':(DummyClassifier(strategy='most_frequent'),{}),'Logistic regression':(LogisticRegression(max_iter=2000),{'model__C':[.1,1,10],'model__class_weight':[None,'balanced']}),'Random forest':(RandomForestClassifier(n_estimators=150,random_state=42,n_jobs=1),{'model__max_depth':[5,12,None],'model__min_samples_leaf':[1,5],'model__class_weight':[None,'balanced']}),'Gradient boosting':(GradientBoostingClassifier(random_state=42),{'model__n_estimators':[100,200],'model__learning_rate':[.05,.1],'model__max_depth':[2,3]})}
cv=StratifiedKFold(5,shuffle=True,random_state=42)
rows=[]; fitted={}; cvrows=[]
for name,(model,grid) in models.items():
    pipe=Pipeline([('pre',pre),('model',model)])
    search=GridSearchCV(pipe,grid,scoring='f1',cv=cv,n_jobs=-1).fit(Xtr,ytr)
    fitted[name]=search.best_estimator_
    cvrows.append({'model':name,'cv_f1':search.best_score_,'params':str(search.best_params_)})
    for stage,est in [('baseline',pipe.fit(Xtr,ytr)),('tuned',search.best_estimator_)]:
        # Record training and test results; selection is based only on CV.
        for split,a,b in [('train',Xtr,ytr),('test',Xte,yte)]:
            pred=est.predict(a); prob=est.predict_proba(a)[:,1]
            rows.append(dict(model=name,stage=stage,split=split,accuracy=accuracy_score(b,pred),precision=precision_score(b,pred,zero_division=0),recall=recall_score(b,pred,zero_division=0),f1=f1_score(b,pred,zero_division=0),roc_auc=roc_auc_score(b,prob)))
            if stage=='tuned' and split=='test':
                ConfusionMatrixDisplay.from_predictions(b,pred); plt.title(name+' test confusion matrix'); plt.tight_layout(); plt.savefig(out/f'{name}_confusion.png',dpi=160); plt.close()
results=pd.DataFrame(rows); results.to_csv(out/'metrics.csv',index=False)
cvresults=pd.DataFrame(cvrows); cvresults.to_csv(out/'cross_validation.csv',index=False)
best=cvresults.sort_values('cv_f1',ascending=False).iloc[0]['model']; print('Selected using CV:',best); print(results.to_string(index=False))
ax=results.query("stage=='tuned' and split=='test'").set_index('model')[['precision','recall','f1','roc_auc']].plot.bar(ylim=(0,1)); ax.set_ylabel('Score'); plt.tight_layout(); plt.savefig(out/'comparison.png',dpi=160); plt.close()
imp=permutation_importance(fitted[best],Xte,yte,scoring='f1',n_repeats=5,random_state=42,n_jobs=-1)
series=pd.Series(imp.importances_mean,index=Xte.columns).sort_values(); series.to_csv(out/'importance.csv'); series.plot.barh(); plt.xlabel('Mean decrease in F1'); plt.tight_layout(); plt.savefig(out/'importance.png',dpi=160); plt.close()
