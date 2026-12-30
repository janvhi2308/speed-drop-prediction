"""All main LightGBM runs: subsets, seeds, weather controls, single variables, early stopping, extensions, windows."""
from lgb import *
T=TR+RD; A=W+T
for k,v in SUB.items(): run(f'lgb_{k}_s42',v)
for s in (1,2,3,4): run(f'lgb_traffic_road_s{s}',T,s); run(f'lgb_all_concat_s{s}',A,s)
for s in (42,1,2):
    run(f'lgb_placebo_s{s}',A,s,placebo=True); run(f'lgb_iid_s{s}',A,s,iid=True); run(f'lgb_all_concat_md_s{s}',A,s,md=True)
    run(f'lgb_tr_nb_s{s}',T+NB,s); run(f'lgb_tr_nb_lag_s{s}',T+NB+LAG,s)
for i,n in enumerate(('temp','rh','precip','pressure','wind','cloud')): run(f'lgb_plus_{n}_s42',[i]+T)
for k in ('traffic_road','all_concat'): run(f'lgb_{k}_es_s42',SUB[k],es=True)
for f in ('F1','F2','F3'):
    for s in (42,1,2): run(f'lgb_traffic_road_{f}_s{s}',T,s,f); run(f'lgb_all_concat_{f}_s{s}',A,s,f)
