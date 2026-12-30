"""PEMS-BAY: same label and features as METR-LA, for two windows. Column-wise to a memmap to keep RAM low."""
import json,urllib.request,os,numpy as np,pandas as pd
from scipy.spatial import cKDTree
B='data_bay/'; os.makedirs(B+'raw',exist_ok=True); g=pd.read_csv(B+'raw/graph_sensor_locations_bay.csv',header=None,names=['id','lat','lon'])
d=pd.read_csv(B+'raw/PEMS-BAY.csv',index_col=0); d.index=pd.to_datetime(d.index); assert [int(c) for c in d.columns]==g.id.tolist()
t=pd.date_range('2017-01-01','2017-06-30 23:55',freq='5min'); v=d.reindex(t).to_numpy('float64'); del d; T,S=v.shape; v[v==0]=np.nan; ok=~np.isnan(v)
def get(u): return json.load(urllib.request.urlopen(u,timeout=60))
if not os.path.exists(B+'raw/weather.csv'):
    V='temperature_2m,relative_humidity_2m,precipitation,pressure_msl,wind_speed_10m,cloud_cover'; o=[]
    for i,lo in enumerate(g.lon.quantile([.05,.5,.95]).round(4)):
        f=pd.DataFrame(get(f'https://archive-api.open-meteo.com/v1/archive?latitude={g.lat.median():.4f}&longitude={lo}&start_date=2017-01-01&end_date=2017-06-30&hourly={V}&timezone=America%2FLos_Angeles&models=era5')['hourly']); f['station']=i; f['lon']=lo; o.append(f)
    pd.concat(o).to_csv(B+'raw/weather.csv',index=False); el=[]
    for a in range(0,S,100): q=g.iloc[a:a+100]; el+=get('https://api.open-meteo.com/v1/elevation?latitude='+','.join(map(str,q.lat))+'&longitude='+','.join(map(str,q.lon)))['elevation']
    g['elevation']=el; g.to_csv(B+'raw/sensors.csv',index=False)
g=pd.read_csv(B+'raw/sensors.csv'); w=pd.read_csv(B+'raw/weather.csv',parse_dates=['time'])
fmin=np.full((T,S),np.nan)
for h in range(1,7): fmin[:T-h]=np.fmin(fmin[:T-h],v[h:])
dv=v-fmin; y=(dv>=15)&(dv/np.maximum(v,5)>=.35); del dv,fmin
ti,si=np.nonzero(ok); np.save(B+'y.npy',y[ok]); np.save(B+'ti.npy',ti.astype('int32')); np.save(B+'si.npy',si.astype('int16'))
st=np.abs(g.lon.to_numpy()[:,None]-np.sort(w.lon.unique())[None]).argmin(1); wn=['temperature_2m','relative_humidity_2m','precipitation','pressure_msl','wind_speed_10m','cloud_cover']
Z=np.stack([w.pivot(index='time',columns='station',values=n).reindex(t.floor('h')).to_numpy()[:,st] for n in wn],2).astype('float32'); print('weather nan',np.isnan(Z).sum()); np.save(B+'raw_w.npy',Z)
c=np.cos(np.radians(37.35)); xy=np.c_[g.lon*c,g.lat]*111.32; D=cKDTree(xy).query(xy,k=6)[0]; dens=1/np.maximum(D[:,1:].mean(1),1e-3); dt=np.hypot(*(xy-np.array([-121.8863*c,37.3382])*111.32).T)
tr=np.full((T,S),np.nan); tr[3:]=v[3:]-v[:-3]; sd=pd.DataFrame(v).rolling(12,min_periods=2).std().to_numpy(); hr=np.asarray(t.hour+t.minute/60)
for name,a in(('bay',114),('baywet',45)):
    ff=np.nanpercentile(v[:a*288],95,axis=0); r=np.clip(v/ff,0,2); n=len(ti); M=np.lib.format.open_memmap(B+f'X_{name}.npy','w+','float32',(n,19))
    cols=[lambda i=i:Z[ti,si,i] for i in range(6)]+[lambda:v[ti,si],lambda:ff[si],lambda:r[ti,si],lambda:tr[ti,si],lambda:sd[ti,si],lambda:np.clip(1-r[ti,si],0,1),lambda:np.sin(2*np.pi*hr/24)[ti],lambda:np.cos(2*np.pi*hr/24)[ti]]+[lambda q=q:np.asarray(q)[si] for q in(g.lat,g.lon,dens,dt,g.elevation)]
    for lo in range(0,19): M[:,lo]=cols[lo]()
    M.flush(); del M
day=ti//288; Y=y[ok]; wet=Z[ti,si,2]>0
for nme,(a,b,e) in {'bay':(114,146,181),'baywet':(45,60,95)}.items():
    for k,(p,q) in dict(train=(0,a),val=(a,b),test=(b,e)).items(): m=(day>=p)&(day<q); print(nme,k,t[p*288].date(),t[q*288-1].date(),int(m.sum()),'pos%',round(100*Y[m].mean(),3),'wet days',len(np.unique(day[m&wet])),'wet%',round(100*wet[m].mean(),1))
