import time; from lib import *; import lightgbm as L
B='data_bay/'; W6=list(range(6)); T=list(range(6,19)); WIN={'bay':(114,146,181),'baywet':(45,60,95)}; DEV=os.environ.get('DEV','cpu'); TH=int(os.environ.get('TH',14))
ti=np.load(B+'ti.npy',mmap_mode='r'); day=np.array(ti)//288; si=np.load(B+'si.npy'); Y=np.load(B+'y.npy').astype('float32')
def rec(name,yv,pv,yt,pt,**k):
    np.save(B+f'preds/{name}.npy',np.r_[pv,pt].astype('float32')); r=dict(name=name,val=metrics(yv,pv),test=metrics(yt,pt),**k); json.dump(r,open(B+f'logs/{name}.json','w')); print(name,'PR',round(r['test']['pr'],4),'ROC',round(r['test']['roc'],4),k,flush=True)
def part(win,kind,lo,hi,rng,mp,ds=4_000_000):
    X=np.load(B+f'X_{win}.npy',mmap_mode='r'); out=np.empty((hi-lo,13 if kind=='tr' else 19),'float32')
    if kind=='tr':
        for i in range(lo,hi,1_000_000): j=min(i+1_000_000,hi); out[i-lo:j-lo]=X[i:j,6:]
        return out
    for i in range(lo,hi,1_000_000): j=min(i+1_000_000,hi); out[i-lo:j-lo]=X[i:j]
    if kind=='placebo':
        Z=np.load(B+'raw_w.npy',mmap_mode='r'); q=np.array(ti[lo:hi]); out[:,:6]=np.array(Z)[mp[q//288]*288+q%288,si[lo:hi]]
    if kind=='iid': out[:,:6]=out[rng.permutation(hi-lo),:6]
    return out
def run(win,kind,seed):
    name=f'lgb_{kind}_{win}_s{seed}'
    if os.path.exists(B+f'logs/{name}.json'): return
    a,b,e=WIN[win]; i=np.searchsorted(day,[0,a,b,e]); rng=np.random.default_rng(seed); mp=np.arange(181); t=time.time()
    for lo,hi in((0,a),(a,b),(b,e)): mp[lo:hi]=lo+rng.permutation(hi-lo)
    y=Y[:i[1]]; P=dict(objective='binary',learning_rate=.05,num_leaves=31,feature_fraction=.8,bagging_fraction=.8,bagging_freq=0,seed=seed,scale_pos_weight=float((y==0).sum()/y.sum()),num_threads=TH,verbose=-1,device_type=DEV)
    D=L.Dataset(part(win,kind,0,i[1],rng,mp),y,params=P,free_raw_data=True).construct(); m=L.train(P,D,500); del D
    p=[m.predict(part(win,kind,i[k],i[k+1],rng,mp),num_threads=TH) for k in(1,2)]
    rec(name,Y[i[1]:i[2]],p[0],Y[i[2]:i[3]],p[1],sec=round(time.time()-t,1),dev=DEV)
if __name__=='__main__':
    for s in map(int,sys.argv[2].split(',')):
        for k in sys.argv[3].split(','): run(sys.argv[1],k,s)
