"""METR-LA LightGBM runs (CPU). Finished runs are skipped. Usage: python src/run_lgb_main.py"""
import sys,time; from lib import *; import lightgbm as L
TH=int(os.environ.get('TH',7))
def drop(X,cols,rng,p=.15):
    X=X.copy(); m=rng.random((len(X),3))<p; allm=m.all(1); m[allm,rng.integers(0,3,allm.sum())]=False
    for k,g in enumerate((W,TR,RD)):
        for c in g:
            if c in cols: X[m[:,k],cols.index(c)]=np.nan
    return X
def run(name,cols,seed=42,fold='main',es=False,placebo=False,md=False,iid=False):
    if os.path.exists(f'results/logs/{name}.json'): return
    X,y,_=load(fold,cols); rng=np.random.default_rng(seed); t=time.time()
    if placebo: # weather block copied from a random other day of the same split, same time of day: keeps marginals, destroys information
        d=np.load('data/ti.npy'); Z=np.load('data/raw_w.npy') # T,S,6
        s=np.load('data/si.npy'); a,b,c=FOLD[fold]; o=0; mp=np.arange(119)
        for lo,hi in((0,a),(a,b),(b,c)): mp[lo:hi]=lo+rng.permutation(hi-lo)
        for q in range(3):
            n=len(X[q]); ii=d[o:o+n]; X[q][:,:6]=Z[np.minimum(mp[ii//288]*288+ii%288,34271),s[o:o+n]]; o+=n
    if iid: # weather rows shuffled across records: same marginals, no day-level coherence
        for q in range(3): X[q][:,:6]=X[q][rng.permutation(len(X[q])),:6]
    if md: X[0]=drop(X[0],cols,rng)
    m=L.LGBMClassifier(n_estimators=3000 if es else 500,learning_rate=.05,num_leaves=31,subsample=.8,colsample_bytree=.8,random_state=seed,scale_pos_weight=float((y[0]==0).sum()/y[0].sum()),n_jobs=TH,verbose=-1)
    kw=dict(eval_set=[(X[1],y[1])],eval_metric='average_precision',callbacks=[L.early_stopping(100,first_metric_only=True,verbose=False)]) if es else {}
    if es: m.set_params(metric='None')
    m.fit(X[0],y[0],**kw)
    save(name,y[1],m.predict_proba(X[1])[:,1],y[2],m.predict_proba(X[2])[:,1],sec=round(time.time()-t,1),cols=cols,seed=seed,trees=m.best_iteration_ or 500,gain=m.booster_.feature_importance('gain').tolist())
    m.booster_.save_model(f'results/logs/{name}.txt')
