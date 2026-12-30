"""Hourly ERA5 (Open-Meteo archive, LOCAL time) at 3 anchors + sensor elevation."""
import json, urllib.request, pandas as pd, numpy as np
g=pd.read_csv('data/raw/graph_sensor_locations.csv')
lat=g.latitude.median(); lons=g.longitude.quantile([.05,.5,.95]).round(4).tolist()
def get(u): return json.load(urllib.request.urlopen(u,timeout=50))
V='temperature_2m,relative_humidity_2m,precipitation,pressure_msl,wind_speed_10m,cloud_cover'
out=[]
for i,lo in enumerate(lons):
    d=get(f'https://archive-api.open-meteo.com/v1/archive?latitude={lat:.4f}&longitude={lo}&start_date=2012-03-01&end_date=2012-06-30&hourly={V}&timezone=America%2FLos_Angeles&models=era5')
    f=pd.DataFrame(d['hourly']); f['station']=i; f['lat']=lat; f['lon']=lo; out.append(f)
w=pd.concat(out); w.to_csv('data/raw/weather_era5_local.csv',index=False)
el=[]
for a in range(0,len(g),100):
    s=g.iloc[a:a+100]
    el+=get('https://api.open-meteo.com/v1/elevation?latitude='+','.join(map(str,s.latitude))+'&longitude='+','.join(map(str,s.longitude)))['elevation']
g['elevation']=el; g.to_csv('data/raw/sensors.csv',index=False)
print(w.shape,w.isna().sum().sum(),'wet hours',(w.precipitation>0).sum(),'anchors',lat,lons)
print('wet hours by month',w[w.precipitation>0].time.str[:7].value_counts().to_dict(),'max',w.precipitation.max())
