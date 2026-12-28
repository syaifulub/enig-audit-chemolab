
import numpy as np, pandas as pd
FEAT=['ln_Rs','ln_Q','n','ln_Rct','ln_Z1','ln_Z10','ln_Z100','ln_Z1000','ln_Z10000','ln_Z100000',
 'ln_v50_ic0','ln_v50_ic2','ln_v50_imax','ln_neg_v50_imin','ln_v50_ipc',
 'ln_v100_ic0','ln_v100_ic2','ln_v100_imax','ln_neg_v100_imin','ln_v100_ipc','ln_Cdl']
ALPHA=1.0
class Problem:
    def __init__(self,path,target,k=5,seed=0):
        X=pd.read_csv(path); d=X[X.jenis=='c1'].dropna(subset=FEAT+[target]).reset_index(drop=True)
        self.d=d; self.F=d[FEAT].values; self.y=d[target].values; self.camp=(d.kampanye=='baru').values.astype(int)
        rng=np.random.default_rng(seed); ug=np.unique(d.desain); f=dict(zip(ug,rng.permutation(len(ug))%k))
        self.fold=np.array([f[g] for g in d.desain]); self.k=k; self.n=len(FEAT); self.cache={}; self.nevals=0
    @staticmethod
    def ridge(X,y):
        mu,sd=X.mean(0),X.std(0)+1e-12; Z=(X-mu)/sd; ym=y.mean()
        b=np.linalg.solve(Z.T@Z+ALPHA*np.eye(Z.shape[1]),Z.T@(y-ym)); return mu,sd,ym,b
    def evaluate(self,mask):
        mask=np.asarray(mask,bool)
        if not mask.any(): mask=mask.copy(); mask[0]=True
        key=mask.tobytes()
        if key in self.cache: return self.cache[key]
        self.nevals+=1; X=self.F[:,mask]; err=[]; inst=[]
        for i in range(self.k):
            tr=self.fold!=i; mu,sd,ym,b=self.ridge(X[tr],self.y[tr])
            err.append((self.y[~tr]-(ym+((X[~tr]-mu)/sd)@b))**2)
            S=[]
            for c in (0,1):
                t=tr&(self.camp==c); mu,sd,ym,b=self.ridge(X[t],self.y[t])
                imp=b*np.abs((X[t]-mu)/sd).mean(0); S.append(imp/ (np.abs(imp).sum()+1e-12))
            inst.append(0.5*np.abs(S[0]-S[1]).sum())
        out=(float(np.sqrt(np.concatenate(err).mean())),float(np.mean(inst)),float(mask.sum()/self.n))
        self.cache[key]=out; return out
