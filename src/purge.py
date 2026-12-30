"""Remove training and validation records whose 30-min label window reaches into the next split."""
import os
if os.environ.get('PART')=='lgb': import lgb as G
else: import nn as Q
from lib import *
ti=np.load('data/ti.npy'); n=np.searchsorted(ti//288,[75,96,119]); keep=[ti[:n[0]]<75*288-6,ti[n[0]:n[1]]<96*288-6]; print('removed',[int((~k).sum()) for k in keep],flush=True)
import lib; old=lib.load
def load2(fold,cols):
    X,y,d=old(fold,cols)
    for q in(0,1): X[q]=X[q][keep[q]]; y[q]=y[q][keep[q]]
    return X,y,d
if os.environ.get('PART')=='lgb':
    G.load=load2
    for s in(42,1,2):
        for k in('traffic_road','all_concat'): G.run(f'lgb_{k}_purge_s{s}',SUB[k],s)
else:
    Q.load=load2; D=Q.data('main'); sv=Q.save
    Q.save=lambda name,*a,**k: sv(name.replace('_main_','_purge_'),*a,**k); import torch; ts=torch.save; torch.save=lambda o,f,*a,**k: ts(o,f.replace('_main_','_purge_'),*a,**k); ex=os.path.exists; os.path.exists=lambda p: ex(p.replace('_main_','_purge_'))
    for s in(42,1,2):
        for k in('mlp','caf'): Q.train(k,s,D)
