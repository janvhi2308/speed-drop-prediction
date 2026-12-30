import numpy as np,pandas as pd
v=pd.read_csv('data/raw/METR-LA.csv',index_col=0).to_numpy('float64'); v[v==0]=np.nan; T,S=v.shape
low=np.zeros((T,S),'int8')
for h in range(1,7):
    f=np.full((T,S),np.nan); f[:T-h]=v[h:]; dv=v-f; low+=((dv>=15)&(dv/np.maximum(v,5)>=.35))
ok=~np.isnan(v); y=low>0; print('share of positives with only 1 future low step',(low[y]==1).mean(),'>=2',(low[y]>=2).mean(),'>=3',(low[y]>=3).mean())
np.save('data/low.npy',low[ok])
te=96*288; tot=0;L=[]
for a,b,n in((0,75*288,'train'),(75*288,te,'val'),(te,T,'test')):
    c=0
    for s in range(S):
        i=np.flatnonzero(y[a:b,s]); c+=0 if len(i)==0 else 1+(np.diff(i)>6).sum()
    print(n,'episodes',c,'positives',y[a:b].sum())
hz=y[te:]; o=ok[te:]; print('test positives by day',[int(q.sum()) for q in np.split(hz,23)])
print('top 10% sensors share of positives',np.sort(hz.sum(0))[::-1][:21].sum()/hz.sum())
r=v[te:]; print('wk')
