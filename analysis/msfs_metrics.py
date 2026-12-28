
import numpy as np
def hv2d(P,ref):
    P=P[np.argsort(P[:,0])]; hv=0.0; best=ref[1]
    for x,y in P:
        if x<ref[0] and y<best: hv+=(ref[0]-x)*(best-y); best=y
    return hv
def hv3d_sliced(F,ref=(1.1,1.1,1.1)):
    """HV eksak untuk minimisasi; f3 diskret, jadi diiris per nilai f3."""
    F=np.asarray(F); F=F[(F<np.array(ref)).all(1)]
    if len(F)==0: return 0.0
    z=np.unique(F[:,2]); z=np.append(z,ref[2]); hv=0.0
    for i in range(len(z)-1):
        S=F[F[:,2]<=z[i]+1e-12][:,:2]; hv+=hv2d(S,ref[:2])*(z[i+1]-z[i])
    return hv
def igd(A,R):
    d=np.sqrt(((R[:,None,:]-A[None,:,:])**2).sum(-1)); return d.min(1).mean()
def nd_mask(F):
    n=len(F); keep=np.ones(n,bool)
    for i in range(n):
        if keep[i]:
            dom=(F<=F[i]).all(1)&(F<F[i]).any(1)
            if dom.any(): keep[i]=False
    return keep
