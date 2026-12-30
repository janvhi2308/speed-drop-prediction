"""Data loading, metrics and saving. Run all scripts from the repository root."""
import sys,os,json
import numpy as np
for _d in ('results/logs','results/preds','data_bay/logs','data_bay/preds'): os.makedirs(_d,exist_ok=True)
W=list(range(0,6)); TR=list(range(6,14)); RD=list(range(14,19)); NB=[19,20,21]; LAG=[22,23,24,25]
SUB={'weather_only':W,'traffic_only':TR,'road_only':RD,'weather_traffic':W+TR,'traffic_road':TR+RD,'weather_road':W+RD,'all_concat':W+TR+RD}
FOLD={'main':(75,96,119),'F1':(31,38,59),'F2':(45,54,75),'F3':(60,75,96)}
def load(fold='main',cols=None):
    """train/val/test slices; free-flow speed and its derivatives use the fold's own training days only."""
    X=np.load('data/X.npy',mmap_mode='r'); y=np.load('data/y.npy'); day=np.load('data/ti.npy')//288; a,b,c=FOLD[fold]
    i=np.searchsorted(day,[a,b,c]); X=np.array(X[:i[2]] if cols is None else X[:i[2]][:,cols]) if fold=='main' else np.array(X[:i[2]])
    if fold!='main':
        si=np.load('data/si.npy')[:i[2]]; ff=np.zeros(207)
        for s in range(207): ff[s]=np.percentile(X[:i[0],6][si[:i[0]]==s],95)
        X[:,7]=ff[si]; X[:,8]=np.clip(X[:,6]/X[:,7],0,2); X[:,11]=np.clip(1-X[:,8],0,1)
        if cols is not None: X=X[:,cols]
    y=y[:i[2]].astype('float32'); sl=[slice(0,i[0]),slice(i[0],i[1]),slice(i[1],i[2])]
    return [X[s] for s in sl],[y[s] for s in sl],day[sl[2]]
def ap(y,p,w=None):
    o=np.argsort(-p,kind='stable'); return ap_sorted(y[o],p[o],None if w is None else w[o])
def ap_sorted(y,p,w=None):
    w=np.ones(len(y)) if w is None else w
    tp=np.cumsum(y*w); n=np.cumsum(w); e=np.r_[np.flatnonzero(np.diff(p)),len(p)-1]
    return float(np.sum(np.diff(np.r_[0,tp[e]])*tp[e]/np.maximum(n[e],1e-9))/tp[-1])
def metrics(y,p,tau=.5):
    from sklearn.metrics import roc_auc_score
    h=p>=tau; tp=(h&(y>0)).sum(); pr=tp/max(h.sum(),1); rc=tp/y.sum()
    return dict(acc=float((h==(y>0)).mean()),prec=float(pr),rec=float(rc),f1=float(2*pr*rc/max(pr+rc,1e-9)),roc=float(roc_auc_score(y,p)),pr=ap(y,p),brier=float(((p-y)**2).mean()))
def save(name,yv,pv,yt,pt,**kw):
    np.save(f'results/preds/{name}.npy',np.r_[pv,pt].astype('float32'))
    r=dict(name=name,val=metrics(yv,pv),test=metrics(yt,pt),**kw); json.dump(r,open(f'results/logs/{name}.json','w'),indent=1)
    print(name,{k:round(v,4) for k,v in r['test'].items()},'valPR',round(r['val']['pr'],4),kw.get('sec'),flush=True)
