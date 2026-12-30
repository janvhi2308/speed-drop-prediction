from lib import *; import lightgbm as L; from masks import *
X,y,_=load('main',W+TR+RD); x=X[2]; Y=y[2]; del X; out={}
for nm in ['lgb_all_concat_s42','lgb_all_concat_s1','lgb_all_concat_s2']+[f'lgb_all_concat_md_s{s}' for s in(42,1,2)]:
    b=L.Booster(model_file=f'results/logs/{nm}.txt')
    for j,r,m in masks(len(Y)):
        z=x.copy()
        for c in(W,TR,RD)[j]: z[m[:,j]==0,c]=np.nan
        out[f'{nm}|{j}|{r}']=metrics(Y,b.predict(z,num_threads=6))
    print(nm,flush=True); json.dump(out,open('results/stress_lgb.json','w'))
