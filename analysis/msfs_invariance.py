
import numpy as np
from itertools import combinations
from scipy import stats, optimize
def ols_resid(X,y):
    A=np.c_[np.ones(len(y)),X] if X.shape[1] else np.ones((len(y),1))
    b,*_=np.linalg.lstsq(A,y,rcond=None); return y-A@b
def icp_pvalue(X,y,env):
    """Uji invariansi residual (Peters, Buhlmann & Meinshausen 2016, versi cepat): rerata (Welch t) dan varians (Levene), Bonferroni x2."""
    r=ols_resid(X,y); a,b=r[env==0],r[env==1]
    p1=stats.ttest_ind(a,b,equal_var=False).pvalue; p2=stats.levene(a,b,center='median').pvalue
    return min(1.0,2*min(p1,p2))
def icp(X,y,env,pre,alpha=0.05):
    """pre: indeks fitur pra-pilih. Kembalikan irisan himpunan diterima dan daftar himpunan diterima."""
    acc=[]
    for k in range(0,len(pre)+1):
        for S in combinations(pre,k):
            if icp_pvalue(X[:,list(S)],y,env)>alpha: acc.append(frozenset(S))
    inter=frozenset.intersection(*acc) if acc else None
    return inter,acc
def irm_linear(X,y,env,lam=10.0,ridge=1.0):
    """IRMv1 linear (Arjovsky dkk. 2019): MSE gabungan + lam * sum_e (dMSE_e/ds |s=1)^2 + ridge*|w|^2. X baku."""
    n,p=X.shape; envs=np.unique(env)
    def f(th):
        w,b0=th[:p],th[p]; tot=0; g=np.zeros(p+1)
        for e in envs:
            m=env==e; Xe,ye=X[m],y[m]; ne=m.sum(); z=Xe@w+b0; r=z-ye
            mse=(r**2).mean(); gm_w=2*Xe.T@r/ne; gm_b=2*r.mean()
            d=2*(r*z).mean()                       # turunan MSE_e(s*z) di s=1
            gd_w=2*(Xe.T@(2*z-ye))/ne; gd_b=2*(2*z-ye).mean()
            tot+=mse+lam*d**2; g[:p]+=gm_w+lam*2*d*gd_w; g[p]+=gm_b+lam*2*d*gd_b
        tot+=ridge*(w@w)/n; g[:p]+=2*ridge*w/n
        return tot,g
    th0=np.r_[np.linalg.lstsq(np.c_[X,np.ones(n)],y,rcond=None)[0]]
    res=optimize.minimize(f,th0,jac=True,method='L-BFGS-B',options=dict(maxiter=5000))
    return res.x[:p],res.x[p]
def coral(Xs,Xt,eps=1.0):
    """CORAL (Sun, Feng & Saenko 2016): putihkan sumber, warnai dengan kovarians target. Data sudah baku."""
    def msqrt(C,inv=False):
        v,U=np.linalg.eigh(C); v=np.clip(v,1e-12,None); return (U*(v**(-0.5 if inv else 0.5)))@U.T
    Cs=np.cov(Xs,rowvar=False)+eps*np.eye(Xs.shape[1]); Ct=np.cov(Xt,rowvar=False)+eps*np.eye(Xs.shape[1])
    return (Xs-Xs.mean(0))@msqrt(Cs,True)@msqrt(Ct)+Xt.mean(0)
