"""Download the public speed data and sensor locations (about 160 MB)."""
import os, urllib.request
Z='https://zenodo.org/api/records/5724362/files/'; G='https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/'
for url,path in ((Z+'METR-LA.csv/content','data/raw/METR-LA.csv'),(G+'graph_sensor_locations.csv','data/raw/graph_sensor_locations.csv'),
                 (Z+'PEMS-BAY.csv/content','data_bay/raw/PEMS-BAY.csv'),(G+'graph_sensor_locations_bay.csv','data_bay/raw/graph_sensor_locations_bay.csv')):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path),exist_ok=True); print('downloading',path,flush=True); urllib.request.urlretrieve(url,path+'.part'); os.replace(path+'.part',path)
