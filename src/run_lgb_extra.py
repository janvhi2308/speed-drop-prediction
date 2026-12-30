"""Climatology feature (leave-one-day-out on training days) and sustained-label sensitivity."""
import lgb as G; from lgb import *
T=TR+RD; ti=np.load('data/ti.npy'); si=np.load('data/si.npy').astype('int64'); day=ti//288
y=np.load('data/y.npy').astype('float32'); k=si*48+(ti%288)//12+24*((day+3)%7>=5); tr=day<75; K=207*48; pi=y[tr].mean()
A=np.bincount(k[tr],y[tr],K); B=np.bincount(k[tr],minlength=K)
kd=k*75+np.where(tr,day,0); a=np.bincount(kd[tr],y[tr],K*75); b=np.bincount(kd[tr],minlength=K*75)
clim=np.where(tr,(A[k]-a[kd]+20*pi)/(B[k]-b[kd]+20),(A[k]+20*pi)/(B[k]+20)).astype('float32'); del a,b,kd
old=load
def withclim(fold,cols):
    X,Y,d=old(fold,[c for c in cols if c<100]); o=0
    for q in range(3): n=len(X[q]); X[q]=np.c_[X[q],clim[o:o+n]]; o+=n
    return X,Y,d
G.load=withclim
for s in(42,1,2): G.run(f'lgb_traffic_clim_s{s}',TR+[100],s); G.run(f'lgb_tr_clim_s{s}',T+[100],s)
low=np.load('data/low.npy')
def sustained(fold,cols):
    X,Y,d=old(fold,cols); o=0
    for q in range(3): n=len(X[q]); Y[q]=(low[o:o+n]>=2).astype('float32'); o+=n
    return X,Y,d
G.load=sustained
for k2 in('traffic_only','traffic_road','all_concat'): G.run(f'lgb_{k2}_sust_s42',SUB[k2])
