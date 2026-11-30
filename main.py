from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.inspection import permutation_importance
out=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
for folder in ['data','results','visualizations']:
    (out/folder).mkdir(exist_ok=True)
data=load_breast_cancer(as_frame=True); X=data.data; y=1-data.target # malignant = 1
X.assign(malignant=y).to_csv(out/'data/dataset.csv',index=False)
print('Dataset shape:', X.shape); print('Class counts:', y.value_counts()); print('Missing values:', X.isna().sum().sum())
y.value_counts().sort_index().rename(index={0:'Benign',1:'Malignant'}).plot.bar(); plt.ylabel('Samples'); plt.tight_layout(); plt.savefig(out/'visualizations/class_distribution.png'); plt.close()
X.describe().to_csv(out/'results/summary_statistics.csv')
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
cv=StratifiedKFold(5,shuffle=True,random_state=42)
models={'Majority baseline':(DummyClassifier(strategy='most_frequent'),{}),'Logistic regression':(LogisticRegression(max_iter=3000),{'model__C':[.01,.1,1,10]}),'SVM':(SVC(probability=True,random_state=42),{'model__C':[.1,1,10],'model__gamma':['scale','auto']}),'Random forest':(RandomForestClassifier(n_estimators=150,random_state=42),{'model__max_depth':[4,8,None]}),'Logistic regression top 10':(LogisticRegression(max_iter=3000),{'model__C':[.01,.1,1,10]})}
rows=[]; fitted={}
for name,(model,grid) in models.items():
    pipe=Pipeline([('scale',StandardScaler()),('select',SelectKBest(f_classif,k=10) if 'top 10' in name else 'passthrough'),('model',model)])
    search=GridSearchCV(pipe,grid,cv=cv,scoring='f1',n_jobs=1).fit(Xtr,ytr)
    fitted[name]=search.best_estimator_; rows.append({'model':name,'cv_f1':search.best_score_,'parameters':str(search.best_params_)})
results=pd.DataFrame(rows).sort_values('cv_f1',ascending=False); results.to_csv(out/'results/model_comparison.csv',index=False)
name=results.iloc[0].model; best=fitted[name]; pred=best.predict(Xte); prob=best.predict_proba(Xte)[:,1]
metrics={'model':name,'accuracy':accuracy_score(yte,pred),'precision':precision_score(yte,pred),'recall':recall_score(yte,pred),'f1':f1_score(yte,pred),'roc_auc':roc_auc_score(yte,prob)}
pd.DataFrame([metrics]).to_csv(out/'results/test_metrics.csv',index=False)
pd.DataFrame({'actual':yte,'predicted':pred,'malignant_probability':prob}).to_csv(out/'results/test_predictions.csv',index=False)
for filename,plot in [('confusion_matrix',lambda:ConfusionMatrixDisplay.from_predictions(yte,pred,display_labels=['Benign','Malignant'])),('roc_curve',lambda:RocCurveDisplay.from_predictions(yte,prob))]:
    plot(); plt.tight_layout(); plt.savefig(out/'visualizations'/(filename+'.png'),dpi=150); plt.close()
results.plot.barh(x='model',y='cv_f1',legend=False,xlim=(0,1)); plt.tight_layout(); plt.savefig(out/'visualizations/comparison.png',dpi=150); plt.close()
imp=permutation_importance(best,Xte,yte,scoring='f1',n_repeats=10,random_state=42)
pd.Series(imp.importances_mean,index=X.columns).sort_values(ascending=False).to_csv(out/'results/feature_importance.csv')
print(results.to_string(index=False)); print(metrics); print(pd.crosstab(yte,pred)); print('missing',X.isna().sum().sum())
