
import numpy as np, pandas as pd
from itertools import combinations
from msfs_problem import FEAT, ALPHA
class FastProblem:
    """Evaluator identik dengan msfs_problem.Problem, memakai matriks Gram yang dihitung sekali per fold."""
    def __init__(self,path,target,k=5,seed=0,keep=None,fold_seed=None):
        X=pd.read_csv(path); d=X[X.jenis=='c1'].dropna(subset=FEAT+[target]).reset_index(drop=True)
        if keep is not None: d=d[keep(d)].reset_index(drop=True)
        self.d=d; self.F=d[FEAT].values; self.y=d[target].values; self.camp=(d.kampanye=='baru').values.astype(int)
        rng=np.random.default_rng(seed if fold_seed is None else fold_seed); ug=np.unique(d.desain); f=dict(zip(ug,rng.permutation(len(ug))%k))
        self.fold=np.array([f[g] for g in d.desain]); self.k=k; self.n=len(FEAT); self.cache={}; self.info={}; self.nevals=0
        self.parts=[]
        for i in range(k):
            tr=self.fold!=i; P={}
            P['pool']=self._prep(self.F[tr],self.y[tr],self.F[~tr],self.y[~tr])
            for c in (0,1):
                t=tr&(self.camp==c); P[c]=self._prep(self.F[t],self.y[t],None,None)
            self.parts.append(P)
        self.n_test=(np.array([ (self.fold==i).sum() for i in range(k)]))
    @staticmethod
    def _prep(X,y,Xt,yt):
        mu,sd=X.mean(0),X.std(0)+1e-12; Z=(X-mu)/sd; ym=y.mean()
        out=dict(G=Z.T@Z,c=Z.T@(y-ym),ym=ym,mabs=np.abs(Z).mean(0))
        if Xt is not None: out['Zt']=(Xt-mu)/sd; out['yt']=yt
        return out
    def _solve(self,P,S):
        G=P['G'][np.ix_(S,S)]+ALPHA*np.eye(len(S)); return np.linalg.solve(G,P['c'][S])
    def evaluate(self,mask,return_info=False):
        mask=np.asarray(mask,bool)
        if not mask.any(): mask=mask.copy(); mask[0]=True
        key=mask.tobytes()
        if key in self.cache: return (self.cache[key],self.info[key]) if return_info else self.cache[key]
        self.nevals+=1; S=np.where(mask)[0]; se=0.0; inst=[]; dis=np.zeros(len(S))
        for P in self.parts:
            b=self._solve(P['pool'],S); r=P['pool']['yt']-(P['pool']['ym']+P['pool']['Zt'][:,S]@b); se+=(r**2).sum()
            Sv=[]
            for c in (0,1):
                bc=self._solve(P[c],S); imp=bc*P[c]['mabs'][S]; Sv.append(imp/(np.abs(imp).sum()+1e-12))
            dd=np.abs(Sv[0]-Sv[1]); inst.append(0.5*dd.sum()); dis+=dd/self.k
        out=(float(np.sqrt(se/len(self.y))),float(np.mean(inst)),float(len(S)/self.n))
        full=np.zeros(self.n); full[S]=dis
        self.cache[key]=out; self.info[key]=full
        return (out,full) if return_info else out
    def enumerate_size(self,k,chunk=20000):
        """Semua subset berukuran k, dievaluasi secara batch. Mengembalikan indeks subset dan (f1,f2)."""
        combs=np.array(list(combinations(range(self.n),k)),dtype=np.int16); f1=np.empty(len(combs)); f2=np.empty(len(combs))
        I=np.eye(k)*ALPHA
        for s in range(0,len(combs),chunk):
            C=combs[s:s+chunk].astype(int); se=np.zeros(len(C)); inst=np.zeros(len(C))
            for P in self.parts:
                Q=P['pool']; G=Q['G'][C[:,:,None],C[:,None,:]]+I; b=np.linalg.solve(G,Q['c'][C][...,None])[...,0]
                pred=Q['ym']+np.einsum('tmk,mk->tm',Q['Zt'][:,C],b); se+=((Q['yt'][:,None]-pred)**2).sum(0)
                Sv=[]
                for c in (0,1):
                    R=P[c]; G=R['G'][C[:,:,None],C[:,None,:]]+I; bc=np.linalg.solve(G,R['c'][C][...,None])[...,0]
                    imp=bc*R['mabs'][C]; Sv.append(imp/(np.abs(imp).sum(1,keepdims=True)+1e-12))
                inst+=0.5*np.abs(Sv[0]-Sv[1]).sum(1)
            f1[s:s+chunk]=np.sqrt(se/len(self.y)); f2[s:s+chunk]=inst/self.k
        return combs,f1,f2
