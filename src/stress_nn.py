from nn import *; from masks import *
X,y,day=data('main'); x=X[2]; Y=y[2]; raw=np.array(np.load('data/X.npy',mmap_mode='r')[-len(Y):,8]); reg=np.digitize(raw,[.4,.65,.85],right=True)
out={}; 
def nets(k):
    for s in(42,1,2,3,4):
        n=make(k).to(DEV); n.load_state_dict(torch.load(f'results/logs/nn_{k}_main_s{s}.pt',weights_only=True)); yield s,n
for k in('caf','cafnodrop','cafstrict','noctx','mean','mlp','mlpdrop'):
    for s,n in nets(k):
        for j,r,m in masks(len(Y)):
            M=torch.from_numpy(m).to(DEV)
            for st in((False,True) if k in('caf','cafnodrop') else (k=='cafstrict',)):
                p=predict(n,x,M,strict=st); out[f'{k}|{s}|{j}|{r}|{"strict" if st else "leaky"}']=metrics(Y,p)
        if k in('caf','noctx','cafstrict','cafnodrop'):
            p,g=predict(n,x,strict=k=='cafstrict',gate=True)
            out[f'gate|{k}|{s}']={'all':g.mean(0).tolist(),'reg':[g[reg==q].mean(0).tolist() for q in range(4)]}
            ab=[]
            for q in range(4):
                I=torch.from_numpy(np.flatnonzero(reg==q)).to(DEV); yy=Y[reg==q]; row=[ap(yy,predict(n,x[I],strict=k=='cafstrict'))]
                for j in range(3): M=torch.ones(len(I),3,device=DEV); M[:,j]=0; row.append(ap(yy,predict(n,x[I],M,strict=True)))
                ab.append(row)
            out[f'ablate|{k}|{s}']=ab
    print(k,flush=True); json.dump(out,open('results/stress_nn.json','w'))
