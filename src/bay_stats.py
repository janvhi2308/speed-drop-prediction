"""PEMS-BAY and boundary-purge summary: seed means, day-block bootstrap, JSON output."""
from lib import *; import glob,re
B='data_bay/'; Y=np.load(B+'y.npy').astype('float32'); day=np.load(B+'ti.npy',mmap_mode='r')//288; WIN={'bay':(114,146,181),'baywet':(45,60,95)}
def boot(y,d,p,W):
    nd=W.shape[0]; o=np.argsort(-p,kind='stable'); ys=y[o]; dd=d[o]; q=np.unique(np.geomspace(1,len(p),4000).astype(int))-1; bn=np.searchsorted(q,np.arange(len(p)))
    T=np.bincount(bn*nd+dd,ys,len(q)*nd).reshape(-1,nd).cumsum(0); C=np.bincount(bn*nd+dd,minlength=len(q)*nd).reshape(-1,nd).cumsum(0); tp=T@W; n=C@W
    return (np.diff(np.vstack([np.zeros(W.shape[1]),tp]),axis=0)*tp/np.maximum(n,1)).sum(0)/tp[-1]
R={}
for w,(a,b,e) in WIN.items():
    i=np.searchsorted(day,[a,b,e]); y=Y[i[1]:i[2]]; d=np.array(day[i[1]:i[2]])-b; nd=e-b; W=np.random.default_rng(0).multinomial(nd,np.ones(nd)/nd,1000).T; bt={};S={}
    for g in('clim','lgb_tr','lgb_all','lgb_placebo','lgb_iid','nn_mlptr','nn_mlp','nn_mlpwide','nn_mean','nn_caf'):
        L=[json.load(open(f))['test'] for f in sorted(glob.glob(B+f'logs/{g}_{w}_s*.json'))]; v=[l['pr'] for l in L]; S[g]=[float(np.mean(v)),float(np.std(v,ddof=1)) if len(v)>1 else 0.,len(v),float(np.mean([l['roc'] for l in L]))]
        bt[g]=np.mean([boot(y,d,np.load(f)[i[1]-i[0]:],W) for f in sorted(glob.glob(B+f'preds/{g}_{w}_s*.npy'))],0)
    df={f'{p}-{q}':[S[p][0]-S[q][0],*np.percentile(bt[p]-bt[q],[2.5,97.5]).tolist()] for p,q in(('lgb_all','lgb_tr'),('lgb_placebo','lgb_tr'),('lgb_iid','lgb_tr'),('lgb_placebo','lgb_all'),('nn_mlp','nn_mlptr'),('nn_caf','nn_mlp'),('nn_caf','nn_mean'),('nn_caf','nn_mlpwide'),('nn_caf','nn_mlptr'))}
    R[w]=dict(S=S,ci={g:np.percentile(x,[2.5,97.5]).tolist() for g,x in bt.items()},diff=df)
    print('##',w); [print(f'{g:12s} {s[0]:.4f} ±{s[1]:.4f} n={s[2]} ROC {s[3]:.4f}',np.round(R[w]['ci'][g],3)) for g,s in S.items()]; [print(k,np.round(v,4)) for k,v in df.items()]
P={}
for g,m in(('lgb_traffic_road',''),('lgb_all_concat',''),('nn_mlp','_main'),('nn_caf','_main')):
    f=lambda x:[json.load(open(f'results/logs/{g}{x}_s{s}.json'))['test']['pr'] for s in(42,1,2) if os.path.exists(f'results/logs/{g}{x}_s{s}.json')]
    P[g]=[f(m),f('_purge')]; print('purge',g,np.round(P[g][0],4),np.round(P[g][1],4),'mean change',round(np.mean(P[g][1])-np.mean(P[g][0]),4) if P[g][1] else '')
json.dump(dict(bay=R,purge=P),open('results/bay_summary.json','w'),indent=1)
