"""Cross-campaign transfer of selected subsets and invariance baselines (Table 6; Supplementary S8).
Writes rq4_transfer.csv, rq4b_invariansi.csv and rq4b_icp_log.csv.

Usage, from the repository root:  python analysis/run_sensor_transfer.py [output_dir]
"""
import importlib
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _rundir import ROOT, prepare

prepare()
warnings.filterwarnings('ignore')

# --- selected subsets, ridge and gradient boosting ---
import sys, numpy as np, pandas as pd, time
sys.path.insert(0,'.'); import msfs_problem as mp, msfs_algos as ma
from sklearn.linear_model import Lasso, LassoCV
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import GradientBoostingRegressor
def restrict(P,keep,seed):
    P.d=P.d[keep].reset_index(drop=True); P.F=P.F[keep]; P.y=P.y[keep]; P.camp=P.camp[keep]
    rng=np.random.default_rng(seed); ug=np.unique(P.d.desain); f=dict(zip(ug,rng.permutation(len(ug))%P.k)); P.fold=np.array([f[g] for g in P.d.desain]); P.cache={}; P.nevals=0
def ridge_fit_pred(Xtr,ytr,Xte): mu,sd,ym,b=mp.Problem.ridge(Xtr,ytr); return ym+((Xte-mu)/sd)@b
def baselines(Z,y,grp):
    out={}
    best=None
    for nc in range(1,8):
        e=[((y[te]-PLSRegression(nc,scale=False).fit(Z[tr],y[tr]).predict(Z[te]).ravel())**2).mean() for tr,te in GroupKFold(5).split(Z,y,grp)]
        if best is None or np.mean(e)<best[1]: best=(nc,np.mean(e))
    m=PLSRegression(best[0],scale=False).fit(Z,y); W=m.x_weights_; Tt=m.x_scores_; Q=m.y_loadings_
    ss=(Tt**2).sum(0)*(Q.ravel()**2); vip=np.sqrt(Z.shape[1]*((W/np.linalg.norm(W,axis=0))**2@ss)/ss.sum()); out['PLS-VIP']=vip>1
    las=LassoCV(cv=list(GroupKFold(5).split(Z,y,grp)),max_iter=50000).fit(Z,y); out['Lasso']=las.coef_!=0
    rng=np.random.default_rng(0); ud=np.unique(grp); sel=np.zeros(Z.shape[1])
    for _ in range(100):
        i=np.isin(grp,rng.choice(ud,len(ud)//2,replace=False)); sel+=Lasso(alpha=las.alpha_,max_iter=50000).fit(Z[i],y[i]).coef_!=0
    out['Stability selection']=sel/100>=0.6; out['Semua fitur']=np.ones(Z.shape[1],bool)
    for k in out:
        if not out[k].any(): out[k]=np.ones(Z.shape[1],bool)
    return out
rows=[]; t0=time.time()
for t in ['ln_ca_end','ln_dpv_max']:
    full=mp.Problem('tabel_fitur.csv',t); D=full.d.copy(); des=np.unique(D.desain)
    for split in range(10):
        rng=np.random.default_rng(500+split); A=set(rng.choice(des,len(des)//2,replace=False)); inA=D.desain.isin(A).values
        P=mp.Problem('tabel_fitur.csv',t); restrict(P,inA,split)
        ma.run_hybrid(P,3000,np.random.default_rng(split))
        K=list(P.cache); X=np.array([np.frombuffer(k,dtype=bool) for k in K]); F=np.array([P.cache[k] for k in K]); NX,NF=ma.nondom(X,F)
        lo,hi=NF.min(0),NF.max(0); hi=np.where(hi>lo,hi,lo+1); Nn=(NF-lo)/(hi-lo)
        subsets={'Knee (hibrida)':NX[np.argmin((Nn**2).sum(1))],'Akurasi saja (min RMSE)':NX[np.argmin(NF[:,0])]}
        Zs=(full.F[inA]-full.F[inA].mean(0))/full.F[inA].std(0); subsets.update(baselines(Zs,full.y[inA],D.desain.values[inA]))
        B=~inA
        for name,m in subsets.items():
            for tr_c,te_c,arah in [(0,1,'lama→baru'),(1,0,'baru→lama')]:
                tr=inA&(full.camp==tr_c); te=B&(full.camp==te_c)
                Xtr,Xte=full.F[tr][:,m],full.F[te][:,m]; ytr,yte=full.y[tr],full.y[te]
                for model in ['Ridge','GBM']:
                    if model=='Ridge': p=ridge_fit_pred(Xtr,ytr,Xte)
                    else: p=GradientBoostingRegressor(n_estimators=200,max_depth=2,learning_rate=0.05,subsample=0.8,random_state=0).fit(Xtr,ytr).predict(Xte)
                    r=yte-p; off=np.median(r)
                    rows.append(dict(target=t,split=split,subset=name,k=int(m.sum()),arah=arah,model=model,rmse=np.sqrt((r**2).mean()),rmse_offset=np.sqrt(((r-off)**2).mean()),r2=1-((r-off)**2).sum()/((yte-yte.mean())**2).sum(),
                                     instab_A=P.evaluate(m)[1]))
    print(t,'selesai',f'{time.time()-t0:.0f}s',flush=True)
T=pd.DataFrame(rows); T.to_csv('rq4_transfer.csv',index=False)
S=T.groupby(['target','model','subset']).agg(k=('k','mean'),instab=('instab_A','mean'),rmse=('rmse','mean'),rmse_offset=('rmse_offset','mean'),r2=('r2','mean'),r2_sd=('r2','std')).round(3)
print(S.to_string())

# --- ICP, IRM, CORAL, pooled calibration ---
import sys, importlib; sys.path.insert(0,'.')
import msfs_problem as mp, msfs_algos as ma, msfs_fast as mf, msfs_algos_eg as M, msfs_invariance as IV
for m in (mf,M,IV): importlib.reload(m)
from sklearn.linear_model import LassoCV
from sklearn.model_selection import GroupKFold
def ridge_fit_pred(Xtr,ytr,Xte): mu,sd,ym,b=mp.Problem.ridge(Xtr,ytr); return ym+((Xte-mu)/sd)@b
def metr(yte,p):
    r=yte-p; off=np.median(r)
    return dict(rmse=np.sqrt((r**2).mean()),rmse_offset=np.sqrt(((r-off)**2).mean()),r2=1-((r-off)**2).sum()/((yte-yte.mean())**2).sum())
def knee(P,runner,seed):
    runner(P,3000,np.random.default_rng(seed))
    K=list(P.cache); X=np.array([np.frombuffer(k,dtype=bool) for k in K]); F=np.array([P.cache[k] for k in K]); NX,NF=ma.nondom(X,F)
    lo,hi=NF.min(0),NF.max(0); hi=np.where(hi>lo,hi,lo+1); return NX[np.argmin((((NF-lo)/(hi-lo))**2).sum(1))]
rows=[]; icp_log=[]; t0=time.time()
T_old=pd.read_csv('rq4_transfer.csv')
for t in ['ln_ca_end','ln_dpv_max']:
    full=mp.Problem('tabel_fitur.csv',t); D=full.d.copy(); des=np.unique(D.desain); n=full.n
    for split in range(10):
        rng=np.random.default_rng(500+split); A=set(rng.choice(des,len(des)//2,replace=False)); inA=D.desain.isin(A).values; B=~inA
        P=mf.FastProblem('tabel_fitur.csv',t,keep=lambda d: d.desain.isin(A).values,fold_seed=split)
        m_old=knee(P,ma.run_hybrid,split)
        P2=mf.FastProblem('tabel_fitur.csv',t,keep=lambda d: d.desain.isin(A).values,fold_seed=split)
        m_eg=knee(P2,lambda P,b,r: M.run_hybrid_eg(P,b,r),split)
        k_ref=T_old[(T_old.target==t)&(T_old.split==split)&(T_old.subset=='Knee (hibrida)')].k.iloc[0]
        # ICP di separuh seleksi, lingkungan = kampanye
        mu,sd=full.F[inA].mean(0),full.F[inA].std(0); Za=(full.F[inA]-mu)/sd; ya=full.y[inA]; ea=full.camp[inA]; ga=D.desain.values[inA]
        las=LassoCV(cv=list(GroupKFold(5).split(Za,ya,ga)),max_iter=50000).fit(Za,ya)
        order=np.lexsort((-np.abs([np.corrcoef(Za[:,j],ya)[0,1] for j in range(n)]),-np.abs(las.coef_)))
        pre=list(order[:8])
        inter,acc=IV.icp(Za,ya,ea,pre)
        best=None
        for S in acc:
            if len(S)==0: continue
            S=sorted(S); e=np.mean([((ya[te]-ridge_fit_pred(Za[tr][:,S],ya[tr],Za[te][:,S]))**2).mean() for tr,te in GroupKFold(5).split(Za,ya,ga)])
            if best is None or e<best[1]: best=(S,e)
        icp_log.append(dict(target=t,split=split,n_diterima=len(acc),irisan=None if inter is None else sorted(int(i) for i in inter),terbaik=None if best is None else [int(i) for i in best[0]]))
        msk=lambda S: np.isin(np.arange(n),list(S))
        subsets={'Knee (hibrida)':m_old,'Knee (hibrida-EG)':m_eg,'Semua fitur':np.ones(n,bool)}
        if inter is not None and len(inter)>0: subsets['ICP irisan']=msk(inter)
        if best is not None: subsets['ICP himpunan diterima terbaik']=msk(best[0])
        for tr_c,te_c,arah in [(0,1,'lama→baru'),(1,0,'baru→lama')]:
            tr=inA&(full.camp==tr_c); te=B&(full.camp==te_c); ta=inA&(full.camp==te_c)
            for name,m in subsets.items():
                rows.append(dict(target=t,split=split,metode=name,k=int(m.sum()),arah=arah,setelan='sumber saja',**metr(full.y[te],ridge_fit_pred(full.F[tr][:,m],full.y[tr],full.F[te][:,m]))))
            if inter is not None and len(inter)==0 or inter is None:
                rows.append(dict(target=t,split=split,metode='ICP irisan',k=0,arah=arah,setelan='sumber saja',**metr(full.y[te],np.full(te.sum(),full.y[tr].mean()))))
            # CORAL: sumber diselaraskan ke fitur target tanpa label (separuh seleksi)
            for name,m in [('CORAL semua fitur',np.ones(n,bool)),('CORAL + knee (hibrida)',m_old)]:
                ms,ss=full.F[tr][:,m].mean(0),full.F[tr][:,m].std(0)
                Zs=(full.F[tr][:,m]-ms)/ss; Zta=(full.F[ta][:,m]-ms)/ss; Zte=(full.F[te][:,m]-ms)/ss
                Zs2=IV.coral(Zs,Zta)
                rows.append(dict(target=t,split=split,metode=name,k=int(m.sum()),arah=arah,setelan='sumber + X target tanpa label',**metr(full.y[te],ridge_fit_pred(Zs2,full.y[tr],Zte))))
            # pelatihan multi-lingkungan: kedua kampanye separuh seleksi berlabel
            Zb=(full.F[te]-mu)/sd
            for lam in [1.0,10.0,100.0]:
                w,b0=IV.irm_linear(Za,ya,ea,lam=lam)
                rows.append(dict(target=t,split=split,metode=f'IRMv1 linear (λ={lam:g})',k=n,arah=arah,setelan='kedua kampanye berlabel',**metr(full.y[te],Zb@w+b0)))
            for name,m in [('ERM gabungan semua fitur',np.ones(n,bool)),('ERM gabungan + knee (hibrida)',m_old)]:
                rows.append(dict(target=t,split=split,metode=name,k=int(m.sum()),arah=arah,setelan='kedua kampanye berlabel',**metr(full.y[te],ridge_fit_pred(full.F[inA][:,m],ya,full.F[te][:,m]))))
        print(t,split,'knee lama k',int(m_old.sum()),'(acuan',k_ref,') EG k',int(m_eg.sum()),'ICP diterima',len(acc),'irisan',None if inter is None else len(inter),f'{time.time()-t0:.0f}s',flush=True)
INV=pd.DataFrame(rows); INV.to_csv('rq4b_invariansi.csv',index=False)
pd.DataFrame(icp_log).to_csv('rq4b_icp_log.csv',index=False)
print(INV.groupby(['target','setelan','metode'])[['k','rmse','rmse_offset','r2']].mean().round(3).to_string())
