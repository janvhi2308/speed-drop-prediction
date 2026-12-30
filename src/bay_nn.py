"""PEMS-BAY networks: whole data set held on the GPU. Same architecture, optimiser and 12 epochs as METR-LA."""
import sys,time; from nn import *
B='data_bay/'; WIN={'bay':(114,146,181),'baywet':(45,60,95)}; win=sys.argv[1]
day=np.array(np.load(B+'ti.npy',mmap_mode='r'))//288; i=np.searchsorted(day,[0,*WIN[win]]); Y=np.load(B+'y.npy').astype('float32'); M=np.load(B+f'X_{win}.npy',mmap_mode='r')
G=torch.empty((i[3],19),device=DEV)
for a in range(0,i[3],1_000_000): b=min(a+1_000_000,i[3]); G[a:b]=torch.from_numpy(np.array(M[a:b])).to(DEV)
for c in range(19):
    if c in(9,10):
        tr=G[:i[1],c]; md=float(np.nanmedian(tr.cpu().numpy())); G[:,c]=torch.nan_to_num(G[:,c],nan=md)
    q=G[:i[1],c].double(); G[:,c]=((G[:,c].double()-q.mean())/q.std(unbiased=False)).float(); del q
X=[G[i[k]:i[k+1]] for k in range(3)]; y=[Y[i[k]:i[k+1]] for k in range(3)]; print('loaded',flush=True)
for s in map(int,sys.argv[2].split(',')):
    for kind in sys.argv[3].split(','):
        name=f'nn_{kind}_{win}_s{s}'
        if os.path.exists(B+f'logs/{name}.json'): continue
        torch.manual_seed(s); yt=torch.from_numpy(y[0]).to(DEV); net=make(kind).to(DEV); opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-4); lo=N.BCEWithLogitsLoss(pos_weight=(yt==0).sum()/yt.sum()); dr=kind in('caf','mean'); best=-1; t=time.time()
        for ep in range(12):
            net.train(); perm=torch.randperm(len(yt),device=DEV)
            for a in range(0,len(yt),8192):
                j=perm[a:a+8192]; b=X[0][j]; m=torch.ones(len(j),3,device=DEV)
                if dr: m=(torch.rand(len(j),3,device=DEV)>=.15).float(); z=m.sum(1)==0; m[z,torch.randint(0,3,(int(z.sum()),),device=DEV)]=1.
                loss=lo(net(b,m,ctx(b,m,False)),yt[j]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            v=ap(y[1],predict(net,X[1]))
            if v>best: best=v; S={k:q.clone() for k,q in net.state_dict().items()}
        net.load_state_dict(S); p=[predict(net,X[1]),predict(net,X[2])]; np.save(B+f'preds/{name}.npy',np.r_[p[0],p[1]].astype('float32'))
        r=dict(name=name,val=metrics(y[1],p[0]),test=metrics(y[2],p[1]),sec=round(time.time()-t,1)); json.dump(r,open(B+f'logs/{name}.json','w')); print(name,'PR',round(r['test']['pr'],4),'ROC',round(r['test']['roc'],4),r['sec'],flush=True)
