
import os, pickle, numpy as np, pandas as pd
import msfs_algos_eg as M
from msfs_metrics import hv3d_sliced, nd_mask
C=os.environ['CS_WORKDIR']+'/.cache/'
norm=pickle.load(open(C+'msfs_norm.pkl','rb'))['norm']
fr=pd.read_csv('front_pareto_eksak.csv')
EX={t:((np.c_[g.f1_rmse,g.f2_instab,g.k/21])-norm[t][0])/(norm[t][1]-norm[t][0]) for t,g in fr.groupby('target')}
CK=[100,200,300,500,750,1000,1500,2000,2500,3000]
def job(a):
    r=M.one_run_fast(a); t=r['target']; lo,hi=norm[t]; E=EX[t]; HVE=hv3d_sliced(E)
    Z=(r['Fall']-lo)/(hi-lo); tr=[]
    for c in CK:
        S=Z[:c]; S=S[nd_mask(S)]; d=np.sqrt(((E[:,None]-S[None])**2).sum(-1)).min(1)
        tr.append((c,hv3d_sliced(S)/HVE,(d<1e-9).mean(),d.mean()))
    info={k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in r['info'].items()} if isinstance(r['info'],dict) else {}
    return dict(alg=r['alg'],target=t,seed=r['seed'],nevals=r['nevals'],trace=tr,info=info,Fall=r['Fall'].astype(np.float32),Xall=np.packbits(r['Xall'],axis=1))
