from bay_lgb import *
wk=(np.array(ti)//288)%7; we=(wk==0)|(wk==6)  # 1 January 2017 was a Sunday
k=si.astype('int64')*48+(np.array(ti)%288)//12+24*we
for w,(a,b,e) in WIN.items():
    i=np.searchsorted(day,[0,a,b,e]); A=np.bincount(k[:i[1]],Y[:i[1]],325*48); C=np.bincount(k[:i[1]],minlength=325*48); r=(A+20*Y[:i[1]].mean())/(C+20)
    rec(f'clim_{w}_s0',Y[i[1]:i[2]],r[k[i[1]:i[2]]],Y[i[2]:i[3]],r[k[i[2]:i[3]]])
