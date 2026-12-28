
import numpy as np
from msfs_algos import nds, crowd, select, nondom, fix, evalpop, tour, rank_cd, init, run_nsga2, run_mopso, run_random
from msfs_fast import FastProblem

def run_hybrid_eg(P,budget,rng,N=40,use_eg=True,use_repair=True,use_aos=True,use_mask=True,
                  pmin=0.1,lr=0.3,p_drop=0.5,p_repair=0.3,tol=0.005):
    """Hibrida dengan operator terpandu penjelasan (EG) dan perbaikan stabilitas.
    EG: buang fitur terpilih dengan peluang ~ ketidaksepakatan SHAP antarkampanye; tambah fitur dengan peluang ~ akurasi univariat.
    Perbaikan: buang fitur paling tidak stabil bila RMSE naik <= tol (relatif)."""
    ops=(['mask'] if use_mask else [])+['cross','flip','de']+(['eg'] if use_eg else [])
    prob=np.ones(len(ops))/len(ops); q=np.ones(len(ops))*0.5
    gain=None
    if use_eg:
        r1=np.array([P.evaluate(np.eye(P.n,dtype=bool)[j])[0] for j in range(P.n)]); gain=(r1.max()-r1)+1e-6; gain=gain/gain.sum()
    X=init(P,N,rng); F=evalpop(P,X); AX,AF=nondom(X,F); g=0; nrep=0; nacc=0
    while P.nevals<budget and g<20*budget//N:
        rank,cd=rank_cd(F); EX=AX; ecd=crowd(AF)
        def elite():
            a,b=rng.integers(len(EX),size=2); return EX[a] if ecd[a]>=ecd[b] else EX[b]
        C=[]; used=[]
        for _ in range(N):
            p=X[tour(F,rank,cd,rng)].copy(); o=rng.choice(len(ops),p=prob); op=ops[o]
            if op=='mask':
                e=elite(); k=1+int(P.n*0.5*rng.random()**3); idx=rng.choice(P.n,k,replace=False); p[idx]=e[idx]
                if rng.random()<0.5: j=rng.integers(P.n); p[j]=~p[j]
            elif op=='cross':
                e=elite(); p=np.where(rng.random(P.n)<0.5,p,e)
            elif op=='flip':
                for j in rng.choice(P.n,1+int(rng.random()<0.3),replace=False): p[j]=~p[j]
            elif op=='de':
                e=elite(); a1,a2=X[rng.integers(N)],X[rng.integers(N)]
                p=np.where((e!=p)&(rng.random(P.n)<0.5),e,p); p=np.where((a1!=a2)&(rng.random(P.n)<0.5),~p,p)
            else:
                _,dis=P.evaluate(p,return_info=True)
                if p.sum()>1 and rng.random()<p_drop:
                    w=dis*p+1e-9*p; j=rng.choice(P.n,p=w/w.sum()); p[j]=False
                else:
                    w=gain*(~p)
                    if w.sum()>0: j=rng.choice(P.n,p=w/w.sum()); p[j]=True
            C.append(fix(p,rng)); used.append(o)
        C=np.array(C); FC=evalpop(P,C)
        if use_repair:
            for i in range(N):
                if C[i].sum()>1 and rng.random()<p_repair and P.nevals<budget:
                    _,dis=P.evaluate(C[i],return_info=True); c2=C[i].copy(); c2[np.argmax(dis*C[i])]=False
                    f2=np.array(P.evaluate(c2)); nrep+=1
                    if f2[0]<=FC[i][0]*(1+tol): C[i],FC[i]=c2,f2; nacc+=1
        nAX,nAF=nondom(np.vstack([AX,C]),np.vstack([AF,FC]))
        keys={x.tobytes() for x in nAX}; prev={x.tobytes() for x in AX}
        rew=np.zeros(len(ops)); cnt=np.zeros(len(ops))
        for c,o in zip(C,used): cnt[o]+=1; rew[o]+=(c.tobytes() in keys and c.tobytes() not in prev)
        _,u=np.unique(nAX,axis=0,return_index=True); AX,AF=nAX[u],nAF[u]
        if use_aos:
            m=cnt>0; q[m]=(1-lr)*q[m]+lr*rew[m]/cnt[m]
            prob=pmin+(1-len(ops)*pmin)*q/q.sum() if q.sum()>0 else np.ones(len(ops))/len(ops); prob=prob/prob.sum()
        X,F=select(np.vstack([X,C]),np.vstack([F,FC]),N); g+=1
    return dict(ops=ops,prob=prob,gen=g,repair_dicoba=nrep,repair_diterima=nacc)

ALGS2={'Hibrida-EG':lambda P,b,r: run_hybrid_eg(P,b,r),
 'Hibrida-EG tanpa operator EG':lambda P,b,r: run_hybrid_eg(P,b,r,use_eg=False),
 'Hibrida-EG tanpa perbaikan':lambda P,b,r: run_hybrid_eg(P,b,r,use_repair=False),
 'Hibrida-EG tanpa AOS':lambda P,b,r: run_hybrid_eg(P,b,r,use_aos=False),
 'Hibrida-EG tanpa masker':lambda P,b,r: run_hybrid_eg(P,b,r,use_mask=False),
 'Hibrida dasar':lambda P,b,r: run_hybrid_eg(P,b,r,use_eg=False,use_repair=False),
 'NSGA-II':run_nsga2,'MOPSO-biner':run_mopso,'Acak':run_random}

def one_run_fast(args):
    alg,target,seed,budget=args
    P=FastProblem('tabel_fitur.csv',target,seed=0); rng=np.random.default_rng(1000+seed)
    info=ALGS2[alg](P,budget,rng)
    K=list(P.cache.keys()); X=np.array([np.frombuffer(k,dtype=bool) for k in K]); F=np.array([P.cache[k] for k in K])
    return dict(alg=alg,target=target,seed=seed,nevals=P.nevals,Xall=X,Fall=F,info=info)
