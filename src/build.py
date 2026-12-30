"""METR-LA: labels and causal features. Writes float32 arrays to data/."""
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
d=pd.read_csv('data/raw/METR-LA.csv',index_col=0,parse_dates=True); s=pd.read_csv('data/raw/sensors.csv')
assert [int(c) for c in d.columns]==s.sensor_id.tolist()
v=d.to_numpy('float64'); T,S=v.shape; v[v==0]=np.nan; ok=~np.isnan(v); t=d.index
f=np.full((T,S),np.nan)
for h in range(1,7): f[:T-h]=np.fmin(f[:T-h],v[h:])
dv=v-f; y=((dv>=15)&(dv/np.maximum(v,5)>=.35))
fut=sum(np.vstack([ok[h:],np.zeros((h,S),bool)]).astype('int8') for h in range(1,7))  # observed future steps
tr=t<'2012-05-15'
ff=np.nanpercentile(v[tr],95,axis=0)
ratio=np.clip(v/ff,0,2); cong=np.clip(1-ratio,0,1)
trend=np.full((T,S),np.nan); trend[3:]=v[3:]-v[:-3]
std=pd.DataFrame(v).rolling(12,min_periods=2).std().to_numpy()
hr=t.hour+t.minute/60; sn=np.sin(2*np.pi*hr/24); cs=np.cos(2*np.pi*hr/24)
R=lambda a:np.repeat(np.asarray(a)[:,None],S,1); C=lambda a:np.repeat(np.asarray(a)[None],T,0)
xy=np.c_[(s.longitude)*np.cos(np.radians(34.1)),s.latitude]*111.32
D,I=cKDTree(xy).query(xy,k=6)
dens=1/D[:,1:].mean(1); dt=np.hypot(*(xy-np.array([-118.2437*np.cos(np.radians(34.1)),34.0522])*111.32).T)
w=pd.read_csv('data/raw/weather_era5_local.csv',parse_dates=['time'])
VW=['temperature_2m','relative_humidity_2m','precipitation','pressure_msl','wind_speed_10m','cloud_cover']
st=np.abs(s.longitude.to_numpy()[:,None]-np.sort(w.lon.unique())[None]).argmin(1)
W=[]; G=[]
for n in VW:
    p=w.pivot(index='time',columns='station',values=n).reindex(t.floor('h')).to_numpy(); W.append(p[:,st]); G.append(p[:,st].astype('float32'))
np.save('data/raw_w.npy',np.stack(G,2))  # weather on the time x sensor grid, used by the placebo control
nb=[v[:,I[:,1:]]]  # T,S,5
nbm=np.nanmean(nb[0],2); nbmin=np.nanmin(nb[0],2)
nbt=np.full((T,S),np.nan); nbt[3:]=nbm[3:]-nbm[:-3]
lag=[np.vstack([np.full((k,S),np.nan),v[:-k]]) for k in (1,2,6,12)]
cols=W+[v,C(ff),ratio,trend,std,cong,R(sn),R(cs),C(s.latitude),C(s.longitude),C(dens),C(dt),C(s.elevation),nbm,nbmin,nbt]+lag
X=np.stack([c[ok].astype('float32') for c in cols],1)
ti,si=np.nonzero(ok)
np.save('data/X.npy',X); np.save('data/y.npy',y[ok]); np.save('data/ti.npy',ti.astype('int32')); np.save('data/si.npy',si.astype('int16')); np.save('data/fut.npy',fut[ok])
print(X.shape,'pos',y[ok].sum(),'nan%',np.isnan(X).mean(0).round(4).tolist())
day=ti//288
wet=X[:,2]>0; print('wet records by split',[(int(wet[(day>=a)&(day<b)].sum())) for a,b in((0,75),(75,96),(96,119))])
print('fraction with no observed future',(fut[ok]==0).mean(),'partial',((fut[ok]>0)&(fut[ok]<6)).mean())
