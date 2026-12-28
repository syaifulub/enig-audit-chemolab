"""Calibration-transfer corrections with transfer standards (Section 5.6; Supplementary S2, S18, S19).
Writes rq4c_*.csv, rq4d_*.csv and ca_diagnosis_nested*.csv.

Usage, from the repository root:  python analysis/run_calibration_transfer.py [output_dir]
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

# --- bias correction and direct standardisation ---
import os, sys, time, numpy as np, pandas as pd; sys.path.insert(0,'.')
import chemo_transfer as CT, msfs_problem as mp, msfs_fast as mf
rows=[]; t0=time.time(); sel_log=[]
for t in ['ln_ca_end','ln_dpv_max']:
    full=mp.Problem('tabel_fitur.csv',t); D=full.d.copy(); des=np.unique(D.desain); F=full.F; y=full.y; camp=full.camp; G=D.desain.values
    both=set(D[D.kampanye=='lama'].desain)&set(D[D.kampanye=='baru'].desain)
    for split in range(10):
        rng=np.random.default_rng(500+split); A=set(rng.choice(des,len(des)//2,replace=False)); inA=D.desain.isin(A).values; inB=~inA
        P=mf.FastProblem('tabel_fitur.csv',t,keep=lambda d: d.desain.isin(A).values,fold_seed=split)
        knee,acc=CT.knee_and_acc(P,split)
        vipm=CT.plsvip_select(F[inA],y[inA],G[inA])
        subsets={'Knee (hybrid)':knee,'Accuracy only':acc,'PLS-VIP':vipm,'All variables':np.ones(F.shape[1],bool)}
        sel_log.append(dict(target=t,split=split,**{k:int(v.sum()) for k,v in subsets.items()}))
        Aboth=sorted(set(A)&both); rs=np.random.default_rng(900+split); perm=list(rs.permutation(Aboth))
        for src,tgt,arah in [(0,1,'1→2'),(1,0,'2→1')]:
            tr=inA&(camp==src); te=inB&(camp==tgt)
            for sname,m in subsets.items():
                S=np.where(m)[0]
                for model in ['Ridge','PLS']:
                    if model=='Ridge': f=CT.ridge_fit(F[tr][:,S],y[tr]); a=None
                    else: f,a=CT.pls_fit(F[tr][:,S],y[tr],G[tr],maxc=min(5,len(S)))
                    praw=f(F[te][:,S]); r=y[te]-praw
                    base=dict(target=t,split=split,arah=arah,subset=sname,k=len(S),model=model,ncomp=a)
                    rows.append(dict(base,method='No correction',n_std=0,**CT.metrics(y[te],praw)))
                    rows.append(dict(base,method='Oracle bias (test median)',n_std=0,**CT.metrics(y[te],praw+np.median(r))))
                    for ns in [6,12,24]:
                        sd=set(perm[:ns]); ms=D.desain.isin(sd).values
                        ss=ms&(camp==src); st=ms&(camp==tgt)
                        # order standards by design so that pairs match
                        Xs=pd.DataFrame(F[ss][:,S],index=G[ss]).sort_index().values; Xt=pd.DataFrame(F[st][:,S],index=G[st]).sort_index().values
                        yt=pd.Series(y[st],index=G[st]).sort_index().values
                        pst=f(Xt); bias=np.mean(yt-pst)
                        rows.append(dict(base,method='Bias correction (standards)',n_std=ns,**CT.metrics(y[te],praw+bias)))
                        bb=np.polyfit(pst,yt,1); rows.append(dict(base,method='Slope/bias correction (standards)',n_std=ns,**CT.metrics(y[te],np.polyval(bb,praw))))
                        T=CT.ds_transform(Xs,Xt); pds=f(T(F[te][:,S])); rows.append(dict(base,method='Direct standardization',n_std=ns,**CT.metrics(y[te],pds)))
                        b2=np.mean(yt-f(T(Xt))); rows.append(dict(base,method='DS + bias correction',n_std=ns,**CT.metrics(y[te],pds+b2)))
        print(t,split,sel_log[-1],f'{time.time()-t0:.0f}s',flush=True)
R=pd.DataFrame(rows); R.to_csv('rq4c_calibration_transfer.csv',index=False); pd.DataFrame(sel_log).to_csv('rq4c_subset_sizes.csv',index=False)
print(R[R.n_std.isin([0,12])].groupby(['target','model','method','subset']).rmse.mean().unstack('subset').round(3).to_string())

# --- PCA-DS and ridge-DS ---
import os, sys, time, numpy as np, pandas as pd; sys.path.insert(0,'.')
import chemo_transfer as CT, chemo_transfer_reg as CR, msfs_problem as mp, msfs_fast as mf
rows=[]; t0=time.time(); masks=[]
for t in ['ln_ca_end','ln_dpv_max']:
    full=mp.Problem('tabel_fitur.csv',t); D=full.d.copy(); des=np.unique(D.desain); F=full.F; y=full.y; camp=full.camp; G=D.desain.values
    both=set(D[D.kampanye=='lama'].desain)&set(D[D.kampanye=='baru'].desain)
    for split in range(10):
        rng=np.random.default_rng(500+split); A=set(rng.choice(des,len(des)//2,replace=False)); inA=D.desain.isin(A).values; inB=~inA
        P=mf.FastProblem('tabel_fitur.csv',t,keep=lambda d: d.desain.isin(A).values,fold_seed=split)
        knee,acc=CT.knee_and_acc(P,split)
        vipm=CT.plsvip_select(F[inA],y[inA],G[inA])
        subsets={'Knee (hybrid)':knee,'Accuracy only':acc,'PLS-VIP':vipm,'All variables':np.ones(F.shape[1],bool)}
        masks+=[dict(target=t,split=split,subset=k,vars=';'.join(np.array(full.feat if hasattr(full,'feat') else mp.FEAT)[v])) for k,v in subsets.items()]
        Aboth=sorted(set(A)&both); rs=np.random.default_rng(900+split); perm=list(rs.permutation(Aboth))
        for src,tgt,arah in [(0,1,'1→2'),(1,0,'2→1')]:
            tr=inA&(camp==src); te=inB&(camp==tgt)
            for sname,m in subsets.items():
                S=np.where(m)[0]
                for model in ['Ridge','PLS']:
                    if model=='Ridge': f=CT.ridge_fit(F[tr][:,S],y[tr]); a=None
                    else: f,a=CT.pls_fit(F[tr][:,S],y[tr],G[tr],maxc=min(5,len(S)))
                    praw=f(F[te][:,S])
                    base=dict(target=t,split=split,arah=arah,subset=sname,k=len(S),model=model,ncomp=a)
                    for ns in [6,12,24]:
                        sd=set(perm[:ns]); ms=D.desain.isin(sd).values; ss=ms&(camp==src); st=ms&(camp==tgt)
                        Xs=pd.DataFrame(F[ss][:,S],index=G[ss]).sort_index().values; Xt=pd.DataFrame(F[st][:,S],index=G[st]).sort_index().values
                        yt=pd.Series(y[st],index=G[st]).sort_index().values
                        for nm,maker in [('DS',lambda: (CT.ds_transform(Xs,Xt),None)),('PCA-DS',lambda: CR.pcads_transform(Xs,Xt)),('Ridge-DS',lambda: CR.ridgeds_transform(Xs,Xt))]:
                            T,par=maker(); pds=f(T(F[te][:,S])); b2=np.mean(yt-f(T(Xt)))
                            rows.append(dict(base,method=nm,n_std=ns,par=par,**CT.metrics(y[te],pds)))
                            rows.append(dict(base,method=nm+' + bias correction',n_std=ns,par=par,**CT.metrics(y[te],pds+b2)))
        print(t,split,f'{time.time()-t0:.0f}s',flush=True)
R=pd.DataFrame(rows); R.to_csv('rq4d_regularised_ds.csv',index=False); pd.DataFrame(masks).to_csv('rq4d_subsets.csv',index=False)
print(R[R.n_std==12].groupby(['target','model','method','subset']).rmse.mean().unstack('subset').round(3).to_string())

# --- diagnosis of the CA target ---
import sys, numpy as np, pandas as pd; sys.path.insert(0,'.')
from scipy import stats
from statsmodels.stats.multitest import multipletests
import msfs_problem as mp
from msfs_problem import FEAT
S=pd.read_csv('rq4d_subsets.csv')
def ridge_pred(Xtr,ytr,Xte):
    mu,sd,ym,b=mp.Problem.ridge(Xtr,ytr); return ym+((Xte-mu)/sd)@b
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
rows=[]
for t in ['ln_ca_end','ln_dpv_max']:
    P=mp.Problem('tabel_fitur.csv',t); d=P.d; y=P.y; camp=P.camp; des=np.unique(d.desain)
    cov={'none':None,'CE area as recorded':np.log(d.ACE.values),'CE area audit-corrected':np.log(np.where(camp==0,d.ARE,d.ACE))}
    for split in range(10):
        rng=np.random.default_rng(500+split); A=set(rng.choice(des,len(des)//2,replace=False)); inA=d.desain.isin(A).values
        knee=S[(S.target==t)&(S.split==split)&(S.subset=='Knee (hybrid)')].vars.iloc[0].split(';')
        for sn,vs in [('All variables',FEAT),('Knee (hybrid)',knee)]:
            X=d[vs].values
            for cn,ex in cov.items():
                Xe=X if ex is None else np.c_[X,ex]
                for src in (0,1):
                    for tgt,setting in [(src,'within'),(1-src,'transfer')]:
                        tr=inA&(camp==src); te=~inA&(camp==tgt); p=ridge_pred(Xe[tr],y[tr],Xe[te]); r=y[te]-p
                        rows.append(dict(target=t,split=split,src=src,setting=setting,subset=sn,covariate=cn,r2=r2(y[te],p),r2_bias=r2(y[te],p+np.median(r)),rmse=np.sqrt((r**2).mean())))
N=pd.DataFrame(rows); N.to_csv('ca_diagnosis_nested.csv',index=False)
print(N.groupby(['target','subset','setting','covariate'])[['r2','r2_bias','rmse']].mean().round(3).to_string())
tests=[]
for (t,sn,st),g in N.groupby(['target','subset','setting']):
    def v(c): return g[g.covariate==c].sort_values(['split','src']).rmse.values
    for a,b in [('CE area audit-corrected','none'),('CE area audit-corrected','CE area as recorded')]:
        x,z=v(a),v(b); tests.append(dict(target=t,subset=sn,setting=st,comparison=f'{a} vs {b}',mean_a=x.mean(),mean_b=z.mean(),a_better=int((x<z).sum()),p=stats.wilcoxon(x,z).pvalue))
T=pd.DataFrame(tests); T['p_holm']=multipletests(T.p,method='holm')[1]; T.to_csv('ca_diagnosis_nested_tests.csv',index=False)
print(T.round(4).to_string(index=False))
