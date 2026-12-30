"""Reference points that need no fusion model: climatology and logistic regression."""
from lib import *; 
X,y,_=load('main',W+TR+RD); ti=np.load('data/ti.npy'); si=np.load('data/si.npy'); n=[len(q) for q in X]; o=np.cumsum([0]+n)
wd=(ti//288+3)%7>=5  # 1 March 2012 was a Thursday
key=si.astype('int64')*48+(ti%288)//12+24*wd
a=np.bincount(key[:n[0]],y[0],207*48); b=np.bincount(key[:n[0]],minlength=207*48); r=(a+20*y[0].mean())/(b+20)
save('climatology',y[1],r[key[o[1]:o[2]]],y[2],r[key[o[2]:o[3]]])
md=np.nanmedian(X[0],0)
for q in X:
    for j in(9,10): q[np.isnan(q[:,j]),j]=md[j]
mu=X[0].mean(0,dtype='float64').astype('float32'); sd=X[0].std(0,dtype='float64').astype('float32')
from sklearn.linear_model import LogisticRegression
rng=np.random.default_rng(42); k=rng.choice(n[0],800000,replace=False)
m=LogisticRegression(class_weight='balanced',max_iter=300).fit((X[0][k]-mu)/sd,y[0][k]); print('iters',m.n_iter_)
save('logreg',y[1],m.predict_proba((X[1]-mu)/sd)[:,1],y[2],m.predict_proba((X[2]-mu)/sd)[:,1])
