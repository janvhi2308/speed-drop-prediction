import numpy as np
RATES=(.1,.2,.3,1.)
def masks(n):
    """identical masks for every model: one uniform draw per record and modality (seed 42)"""
    u=np.random.default_rng(42).random((n,3)).astype('float32')
    for k in range(3):
        for r in RATES:
            m=np.ones((n,3),'float32'); m[u[:,k]<r,k]=0; yield k,r,m
