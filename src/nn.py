import sys,time; from lib import *; import torch, torch.nn as N
torch.set_num_threads(2); DEV='cuda' if torch.cuda.is_available() else 'cpu'
def mlp2(d,h,o,p,last=True):
    l=[N.Linear(d,h),N.LayerNorm(h),N.GELU(),N.Dropout(p),N.Linear(h,o)]
    return N.Sequential(*(l+[N.LayerNorm(o),N.GELU()] if last else l))
class Fusion(N.Module):
    """mode: ctx = gate with explicit context; noctx = gate without explicit context; mean = availability-weighted average, no gate"""
    def __init__(s,mode='ctx',p=.2):
        super().__init__(); s.mode=mode; s.E=N.ModuleList([mlp2(d,128,64,p) for d in(6,8,5)]); s.mu=N.Parameter(torch.zeros(3,64))
        if mode!='mean': s.G=mlp2(195+(4 if mode=='ctx' else 0),128,3,p,False)
        s.H=mlp2(64,64,1,p,False)
    def forward(s,x,m,c,gate=False):
        z=torch.stack([e(v) for e,v in zip(s.E,(x[:,:6],x[:,6:14],x[:,14:19]))],1); z=m[...,None]*z+(1-m[...,None])*s.mu
        if s.mode=='mean': w=m/m.sum(1,keepdim=True)
        else:
            i=[z.flatten(1),m]; i=[c]+i if s.mode=='ctx' else i
            w=torch.softmax(s.G(torch.cat(i,1)).masked_fill(m==0,-1e9),1)
        o=s.H((w[...,None]*z).sum(1))[:,0]; return (o,w) if gate else o
class MLP(N.Module):
    def __init__(s,cols,p=.2,h=(128,64)):
        super().__init__(); s.cols=cols; d=len(cols); l=[]
        for a in h: l+=[N.Linear(d,a),N.LayerNorm(a),N.GELU(),N.Dropout(p)]; d=a
        s.f=N.Sequential(*l,N.Linear(d,1)); g=[0 if k<6 else 1 if k<14 else 2 for k in cols]; s.register_buffer('g',torch.tensor(g))
    def forward(s,x,m,c): return s.f(x[:,s.cols]*m[:,s.g])[:,0]
CI=[2,11,12,13]; ALL=list(range(19))
def ctx(x,m,strict):
    c=x[:,CI]
    if strict: c=c.clone(); c[:,0]*=m[:,0]; c[:,1]*=m[:,1]
    return c
def predict(net,x,m=None,strict=False,gate=False):
    net.eval(); P=[];G=[]
    with torch.no_grad():
        for i in range(0,len(x),32768):
            b=x[i:i+32768]; mm=torch.ones(len(b),3,device=b.device) if m is None else m[i:i+32768]; c=ctx(b,mm,strict)
            if gate: o,w=net(b,mm,c,True); G.append(w)
            else: o=net(b,mm,c)
            P.append(torch.sigmoid(o))
    p=torch.cat(P).cpu().numpy(); return (p,torch.cat(G).cpu().numpy()) if gate else p
def make(kind):
    return {'caf':lambda:Fusion('ctx'),'cafstrict':lambda:Fusion('ctx'),'cafnodrop':lambda:Fusion('ctx'),'noctx':lambda:Fusion('noctx'),'mean':lambda:Fusion('mean'),
     'mlp':lambda:MLP(ALL),'mlpdrop':lambda:MLP(ALL),'mlptr':lambda:MLP(ALL[6:]),'mlpwide':lambda:MLP(ALL,h=(256,192))}[kind]()
def data(fold):
    X,y,day=load(fold,ALL); md=np.nanmedian(X[0],0)
    for q in X:
        for j in(9,10): q[np.isnan(q[:,j]),j]=md[j]
    mu=X[0].mean(0,dtype='float64'); sd=X[0].std(0,dtype='float64'); 
    for q in X: q-=mu.astype('float32'); q/=sd.astype('float32')
    return [torch.from_numpy(q).to(DEV) for q in X],y,day
def train(kind,seed,D,fold='main',epochs=12):
    name=f'nn_{kind}_{fold}_s{seed}'
    if os.path.exists(f'results/logs/{name}.json'): return
    torch.manual_seed(seed); X,y,_=D; Y=torch.from_numpy(y[0]).to(DEV); net=make(kind).to(DEV); npar=sum(p.numel() for p in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-4); lo=N.BCEWithLogitsLoss(pos_weight=(Y==0).sum()/Y.sum())
    dr=kind in('caf','cafstrict','noctx','mean','mlpdrop'); st=kind=='cafstrict'; best=-1; t=time.time(); H=[]
    for ep in range(epochs):
        net.train(); perm=torch.randperm(len(Y),device=DEV)
        for i in range(0,len(Y),8192):
            j=perm[i:i+8192]; b=X[0][j]; m=torch.ones(len(j),3,device=DEV)
            if dr:
                m=(torch.rand(len(j),3,device=DEV)>=.15).float(); z=m.sum(1)==0; m[z,torch.randint(0,3,(int(z.sum()),),device=DEV)]=1.
            loss=lo(net(b,m,ctx(b,m,st)),Y[j]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        a=ap(y[1],predict(net,X[1],strict=st)); H.append(a)
        if a>best: best=a; S={k:v.clone() for k,v in net.state_dict().items()}
    net.load_state_dict(S); torch.save(S,f'results/logs/{name}.pt')
    save(name,y[1],predict(net,X[1],strict=st),y[2],predict(net,X[2],strict=st),sec=round(time.time()-t,1),params=npar,hist=H,seed=seed)
if __name__=='__main__':
    fold=sys.argv[1]; D=data(fold); ep=int(os.environ.get('EP',12))
    for k in sys.argv[3].split(','):
        for s in sys.argv[2].split(','): train(k,int(s),D,fold,ep)
