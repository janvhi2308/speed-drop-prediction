"""Seed summary, day-block bootstrap, calibration, alarm-budget operating points."""
from lib import *; import glob
from sklearn.isotonic import IsotonicRegression
y=np.load('data/y.npy').astype('float32'); day=np.load('data/ti.npy')//288; si=np.load('data/si.npy')
a,b=np.searchsorted(day,[75,96]); yv,yt=y[a:b],y[b:]; dt=day[b:]-96; nv=b-a
L={os.path.basename(f)[:-5]:json.load(open(f)) for f in glob.glob('results/logs/*.json')}
def P(n): q=np.load(f'results/preds/{n}.npy'); return q[:nv],q[nv:]
G={}
for n in L:
    g,s=n.rsplit('_s',1) if '_s' in n and n.rsplit('_s',1)[1].isdigit() else (n,'0'); G.setdefault(g,[]).append(n)
R={'seeds':{g:{m:[float(np.mean([L[n]['test'][m] for n in ns])),float(np.std([L[n]['test'][m] for n in ns],ddof=1)) if len(ns)>1 else 0.,len(ns)] for m in L[ns[0]]['test']} for g,ns in G.items()}}
B=np.random.default_rng(0).multinomial(23,np.ones(23)/23,1000)
def boot(p):
    o=np.argsort(-p,kind='stable'); ys=yt[o]; d=dt[o]; ps=p[o]; e=np.r_[np.flatnonzero(np.diff(ps)),len(ps)-1]; r=[]
    # cumulate on a 4000-point grid of ranks per day: exact counts at the grid, AP by trapezoid-free step sum
    q=np.unique(np.r_[np.unique(np.geomspace(1,len(ps),4000).astype(int))-1]); T=np.zeros((len(q),23)); N=np.zeros((len(q),23)); bn=np.searchsorted(q,np.arange(len(ps)))
    np.add.at(T,(bn,d),ys); np.add.at(N,(bn,d),1); T=T.cumsum(0); N=N.cumsum(0); tp=T@B.T; n=N@B.T
    return ((np.diff(np.vstack([np.zeros(1000),tp]),axis=0)*tp/np.maximum(n,1)).sum(0)/tp[-1])
main={g:ns for g,ns in G.items() if not any(f'_F{i}' in g for i in(1,2,3)) and 'sust' not in g}
bt={g:np.mean([boot(P(n)[1]) for n in ns[:5]],0) for g,ns in main.items()}
R['ci']={g:np.percentile(v,[2.5,97.5]).tolist() for g,v in bt.items()}
pairs=[('lgb_all_concat','lgb_traffic_road'),('lgb_weather_traffic','lgb_traffic_only'),('nn_caf_main','nn_mlp_main'),('nn_caf_main','nn_mlpdrop_main'),('nn_caf_main','nn_noctx_main'),('nn_caf_main','nn_mean_main'),('nn_caf_main','nn_cafnodrop_main'),('nn_cafnodrop_main','nn_mlp_main'),('nn_caf_main','nn_cafstrict_main'),('nn_caf_main','nn_mlpwide_main'),('nn_mlptr_main','nn_mlp_main'),('nn_caf_main','lgb_traffic_road'),('nn_caf_main','lgb_all_concat'),('nn_mlptr_main','nn_caf_main'),('lgb_placebo','lgb_all_concat'),('lgb_placebo','lgb_traffic_road'),('lgb_iid','lgb_traffic_road'),('lgb_tr_nb','lgb_traffic_road'),('lgb_tr_nb_lag','lgb_traffic_road'),('lgb_traffic_clim','lgb_traffic_road'),('lgb_tr_clim','lgb_traffic_road')]
R['diff']={f'{p}-{q}':[float((bt[p]-bt[q]).mean()),*np.percentile(bt[p]-bt[q],[2.5,97.5]).tolist(),R['seeds'][p]['pr'][0]-R['seeds'][q]['pr'][0]] for p,q in pairs if p in bt and q in bt}
R['op']={}
for g in('lgb_traffic_road','lgb_all_concat','lgb_tr_nb_lag','nn_caf_main','nn_mlp_main','nn_mlpdrop_main','climatology','lgb_tr_clim'):
    if g not in main: continue
    pv,pt=P(main[g][0]); ir=IsotonicRegression(out_of_bounds='clip').fit(pv,yv); c=ir.predict(pt); 
    s=np.sort(pv)[::-1]; o={'brier_raw':metrics(yt,pt)['brier'],'brier_iso':float(((c-yt)**2).mean())}
    cs=np.cumsum(yv[np.argsort(-pv)]); k=np.arange(1,len(pv)+1); f1=2*cs/(k+yv.sum()); th=s[f1.argmax()]; o['f1tuned']=metrics(yt,pt,th)
    for bud in(.01,.03,.05): o[f'bud{bud}']=metrics(yt,pt,s[int(bud*nv)])|{'alarm':float((pt>=s[int(bud*nv)]).mean())}
    R['op'][g]=o
R['brier_ref']=float(((yv.mean()-yt)**2).mean())
json.dump(R,open('results/summary.json','w'),indent=1)
if __name__=='__main__':
    for g in sorted(R['seeds'],key=lambda g:-R['seeds'][g]['pr'][0]): v=R['seeds'][g]; print(f"{g:28s} n={v['pr'][2]} PR {v['pr'][0]:.4f}±{v['pr'][1]:.4f} ROC {v['roc'][0]:.4f}±{v['roc'][1]:.4f} F1 {v['f1'][0]:.4f} Br {v['brier'][0]:.4f} CI {np.round(R['ci'].get(g,[0,0]),4)}")
    for k,v in R['diff'].items(): print(k,np.round(v,4))
    for k,v in R['op'].items(): print(k,'raw',round(v['brier_raw'],4),'iso',round(v['brier_iso'],4),{q:(round(v[q]['prec'],3),round(v[q]['rec'],3),round(v[q]['f1'],3)) for q in v if isinstance(v[q],dict)})
    print('brier ref',R['brier_ref'])
