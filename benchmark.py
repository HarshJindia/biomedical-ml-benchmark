"""Reproducible educational benchmark on the public WDBC feature dataset."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, balanced_accuracy_score,
    f1_score, brier_score_loss, roc_curve, precision_recall_curve, confusion_matrix)
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def load_data(seed=42):
    d = load_breast_cancer(as_frame=True)
    # The source encodes malignant=0. Explicitly define the positive class.
    y = (d.target == 0).astype(int)
    tr, te = train_test_split(np.arange(len(y)), test_size=.25, random_state=seed, stratify=y)
    return d.data.iloc[tr], d.data.iloc[te], y.iloc[tr], y.iloc[te]


def candidate_models(seed):
    return {
        'Logistic regression': (Pipeline([('scale', StandardScaler()), ('model', LogisticRegression(max_iter=1000, random_state=seed))]), {'model__C':[.1,1,10]}),
        'Random forest': (RandomForestClassifier(n_estimators=160, random_state=seed, n_jobs=1), {'max_depth':[4,8,None], 'min_samples_leaf':[2,4]}),
        'RBF SVM': (Pipeline([('scale', StandardScaler()), ('model', SVC(kernel='rbf', probability=True, random_state=seed))]), {'model__C':[.1,1,10]}),
        'Deep MLP': (Pipeline([('scale', StandardScaler()), ('model', MLPClassifier(hidden_layer_sizes=(32,16), activation='relu', solver='adam', early_stopping=True, max_iter=500, random_state=seed))]), {'model__alpha':[.0001,.001,.01]})
    }


def bootstrap_auc(y, probability, *, seed=42, n_boot=500):
    """Resample held-out rows; do not refit or select a decision threshold."""
    y = np.asarray(y); probability = np.asarray(probability)
    if len(y)!=len(probability) or len(np.unique(y))!=2 or n_boot<2:
        raise ValueError('Expected aligned binary truth and probabilities')
    rng=np.random.default_rng(seed); values=[]
    for _ in range(n_boot):
        i=rng.integers(0,len(y),len(y))
        if len(np.unique(y[i]))==2:
            values.append(roc_auc_score(y[i],probability[i]))
    if len(values)<2: raise ValueError('Insufficient valid bootstrap draws')
    return tuple(np.quantile(values,[.025,.975]))


def run(out, seed=42):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    X_train,X_test,y_train,y_test=load_data(seed)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed)
    results=[]; predictions={}; fits={}
    for name,(model,grid) in candidate_models(seed).items():
        tuned=GridSearchCV(model,grid,scoring='roc_auc',cv=cv,n_jobs=1,refit=True)
        tuned.fit(X_train,y_train)
        proba=tuned.predict_proba(X_test)[:,1]
        pred=(proba>=.5).astype(int)
        lo,hi=bootstrap_auc(y_test,proba,seed=seed)
        results.append({'model':name,'cv_auc':tuned.best_score_,'test_auc':roc_auc_score(y_test,proba),
                        'auc_ci_low':lo,'auc_ci_high':hi,'average_precision':average_precision_score(y_test,proba),
                        'balanced_accuracy':balanced_accuracy_score(y_test,pred),'f1':f1_score(y_test,pred),
                        'brier_score':brier_score_loss(y_test,proba),'best_params':str(tuned.best_params_)})
        predictions[name]=proba; fits[name]=tuned.best_estimator_
    metrics=pd.DataFrame(results).sort_values('cv_auc',ascending=False)
    metrics.to_csv(out/'metrics.csv',index=False)
    pd.DataFrame({'split':['train','test'],'n':[len(y_train),len(y_test)],'positive_cases':[int(y_train.sum()),int(y_test.sum())]}).to_csv(out/'split_summary.csv',index=False)
    # Select by training CV, not held-out performance.
    chosen=metrics.model.iloc[0]; p=predictions[chosen]
    perm=permutation_importance(fits[chosen],X_test,y_test,scoring='roc_auc',n_repeats=15,random_state=seed,n_jobs=1)
    importance=pd.DataFrame({'feature':X_test.columns,'importance_mean':perm.importances_mean,'importance_sd':perm.importances_std}).sort_values('importance_mean',ascending=False)
    importance.to_csv(out/'permutation_importance.csv',index=False)
    pd.DataFrame(confusion_matrix(y_test,(p>=.5).astype(int),labels=[0,1]),index=['true_0','true_1'],columns=['pred_0','pred_1']).to_csv(out/'selected_confusion.csv')
    fig,axes=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    fig.suptitle('Biomedical ML benchmark | locked held-out evaluation',fontweight='bold',fontsize=15)
    for name,prob in predictions.items():
        fpr,tpr,_=roc_curve(y_test,prob); axes[0,0].plot(fpr,tpr,label=name)
        precision,recall,_=precision_recall_curve(y_test,prob);axes[0,1].plot(recall,precision,label=name)
    axes[0,0].plot([0,1],[0,1],'--',color='gray',lw=.8);axes[0,0].set(title='Held-out ROC curves',xlabel='False positive rate',ylabel='True positive rate');axes[0,0].legend(fontsize=8,frameon=False)
    axes[0,1].axhline(y_test.mean(),ls='--',color='gray',lw=.8);axes[0,1].set(title='Held-out precision–recall',xlabel='Recall',ylabel='Precision')
    order=metrics.sort_values('test_auc');axes[1,0].barh(order.model,order.test_auc,color='#236b8e');axes[1,0].errorbar(order.test_auc,order.model,xerr=[np.maximum(0,order.test_auc-order.auc_ci_low),np.maximum(0,order.auc_ci_high-order.test_auc)],fmt='none',color='#333',capsize=3);axes[1,0].set(xlim=(0,1.02),xlabel='ROC AUC (bootstrap 95% interval)',title='Held-out discrimination')
    imp=importance.head(8).sort_values('importance_mean');axes[1,1].barh(imp.feature,imp.importance_mean,color='#397f70');axes[1,1].set(title=f'Permutation importance: {chosen}',xlabel='Mean decrease in held-out AUC')
    plt.rcParams['svg.fonttype']='none';plt.rcParams['svg.hashsalt']='biomedical-ml'
    fig.savefig(out/'overview.svg',metadata={'Date':None});plt.close(fig)
    return metrics


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',default='results');args=parser.parse_args()
    print(run(args.out).to_string(index=False))
