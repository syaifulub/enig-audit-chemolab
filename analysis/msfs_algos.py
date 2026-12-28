
import numpy as np
from msfs_problem import Problem

def nds(F):
    n=len(F); S=[[] for _ in range(n)]; c=np.zeros(n,int); fronts=[[]]; rank=np.zeros(n,int)
    le=(F[:,None,:]<=F[None,:,:]).all(2); lt=(F[:,None,:]<F[None,:,:]).any(2); dom=le&lt
    for i in range(n):
        S[i]=list(np.where(dom[i])[0]); c[i]=dom[:,i].sum()
        if c[i]==0: fronts[0].append(i)
    k=0
    while fronts[k]:
        nxt=[]
        for i in fronts[k]:
            for j in S[i]:
                c[j]-=1
                if c[j]==0: rank[j]=k+1; nxt.append(j)
        k+=1; fronts.append(nxt)
    return fronts[:-1],rank
def crowd(F):
    n,m=F.shape; d=np.zeros(n)
    if n<=2: return np.full(n,np.inf)
    for j in range(m):
        o=np.argsort(F[:,j]); r=F[o[-1],j]-F[o[0],j]; d[o[0]]=d[o[-1]]=np.inf
        if r>0: d[o[1:-1]]+=(F[o[2:],j]-F[o[:-2],j])/r
    return d
def select(X,F,N):
    fr,_=nds(F); keep=[]
    for f in fr:
        if len(keep)+len(f)<=N: keep+=f
        else:
            cd=crowd(F[f]); keep+=list(np.array(f)[np.argsort(-cd)][:N-len(keep)]); break
    keep=np.array(keep); return X[keep],F[keep]
def nondom(X,F):
    fr,_=nds(F); i=np.array(fr[0]); return X[i],F[i]
def fix(x,rng):
    if not x.any(): x[rng.integers(len(x))]=True
    return x
def evalpop(P,X): return np.array([P.evaluate(x) for x in X])
def tour(F,rank,cd,rng):
    a,b=rng.integers(len(F),size=2)
    if rank[a]!=rank[b]: return a if rank[a]<rank[b] else b
    return a if cd[a]>=cd[b] else b
def rank_cd(F):
    fr,rank=nds(F); cd=np.zeros(len(F))
    for f in fr: cd[f]=crowd(F[f])
    return rank,cd
def init(P,N,rng):
    return np.array([fix(rng.random(P.n)<rng.uniform(0.1,0.6),rng) for _ in range(N)])

def run_random(P,budget,rng,N=40):
    g=0
    while P.nevals<budget and g<50*budget:
        P.evaluate(fix(rng.random(P.n)<rng.uniform(0.05,0.8),rng)); g+=1

def run_nsga2(P,budget,rng,N=40):
    X=init(P,N,rng); F=evalpop(P,X); g=0
    while P.nevals<budget and g<20*budget//N:
        rank,cd=rank_cd(F); C=[]
        for _ in range(N):
            a,b=X[tour(F,rank,cd,rng)],X[tour(F,rank,cd,rng)]
            c=np.where(rng.random(P.n)<0.5,a,b) if rng.random()<0.9 else a.copy()
            c=c^(rng.random(P.n)<1/P.n); C.append(fix(c,rng))
        C=np.array(C); FC=evalpop(P,C); X,F=select(np.vstack([X,C]),np.vstack([F,FC]),N); g+=1

def run_mopso(P,budget,rng,N=40,w=0.7,c1=1.5,c2=1.5,vmax=4.0,cap=100):
    X=init(P,N,rng); V=rng.uniform(-1,1,(N,P.n)); F=evalpop(P,X); PB,PF=X.copy(),F.copy()
    AX,AF=nondom(X,F); g=0
    while P.nevals<budget and g<20*budget//N:
        cd=crowd(AF)
        for i in range(N):
            a,b=rng.integers(len(AF),size=2); L=AX[a] if cd[a]>=cd[b] else AX[b]
            V[i]=np.clip(w*V[i]+c1*rng.random(P.n)*(PB[i].astype(float)-X[i])+c2*rng.random(P.n)*(L.astype(float)-X[i]),-vmax,vmax)
            X[i]=fix(rng.random(P.n)<1/(1+np.exp(-V[i])),rng)
        F=evalpop(P,X)
        for i in range(N):
            if (F[i]<=PF[i]).all() and (F[i]<PF[i]).any() or (not((PF[i]<=F[i]).all() and (PF[i]<F[i]).any()) and rng.random()<0.5):
                PB[i],PF[i]=X[i].copy(),F[i]
        AX,AF=nondom(np.vstack([AX,X]),np.vstack([AF,F]))
        _,u=np.unique(AX,axis=0,return_index=True); AX,AF=AX[u],AF[u]
        if len(AF)>cap: o=np.argsort(-crowd(AF))[:cap]; AX,AF=AX[o],AF[o]
        g+=1

def run_hybrid(P,budget,rng,N=40,use_mask=True,use_aos=True,use_div=True,use_arch=True,pmin=0.1,lr=0.3,div_th=0.12):
    ops=['mask','cross','flip','de'] if use_mask else ['cross','flip','de']
    prob=np.ones(len(ops))/len(ops); q=np.ones(len(ops))*0.5
    X=init(P,N,rng); F=evalpop(P,X); AX,AF=nondom(X,F); g=0; nlow=0; divs=[]
    while P.nevals<budget and g<20*budget//N:
        rank,cd=rank_cd(F)
        if use_arch: EX=AX; ecd=crowd(AF)
        else:
            f0=np.where(rank==0)[0]; EX=X[f0]; ecd=cd[f0]
        def elite():
            a,b=rng.integers(len(EX),size=2); return EX[a] if ecd[a]>=ecd[b] else EX[b]
        div=np.mean([(X[i]!=X[j]).mean() for i in range(N) for j in range(i+1,N)])
        low=use_div and div<div_th; nlow+=int(low); divs.append(div)
        C=[]; used=[]
        for _ in range(N):
            p=X[tour(F,rank,cd,rng)].copy(); o=rng.choice(len(ops),p=prob); op=ops[o]
            if op=='mask':
                e=elite(); k=1+int(P.n*0.5*rng.random()**3); idx=rng.choice(P.n,k,replace=False)
                p[idx]=e[idx]
                if rng.random()<0.5: j=rng.integers(P.n); p[j]=~p[j]
            elif op=='cross':
                e=elite(); p=np.where(rng.random(P.n)<0.5,p,e)
            elif op=='flip':
                for j in rng.choice(P.n,1+int(rng.random()<0.3),replace=False): p[j]=~p[j]
            else:
                e=elite(); r1,r2=X[rng.integers(N)],X[rng.integers(N)]
                p=np.where((e!=p)&(rng.random(P.n)<0.5),e,p); p=np.where((r1!=r2)&(rng.random(P.n)<0.5),~p,p)
            if low: p=p^(rng.random(P.n)<2/P.n)
            C.append(fix(p,rng)); used.append(o)
        if low:
            for t in rng.choice(N,max(1,N//10),replace=False): C[t]=fix(rng.random(P.n)<rng.uniform(0.1,0.6),rng)
        C=np.array(C); FC=evalpop(P,C)
        nAX,nAF=nondom(np.vstack([AX,C]),np.vstack([AF,FC]))
        keys={x.tobytes() for x in nAX}; prev={x.tobytes() for x in AX}
        rew=np.zeros(len(ops)); cnt=np.zeros(len(ops))
        for c,o in zip(C,used): cnt[o]+=1; rew[o]+= (c.tobytes() in keys and c.tobytes() not in prev)
        _,u=np.unique(nAX,axis=0,return_index=True); AX,AF=nAX[u],nAF[u]
        if use_aos:
            m=cnt>0; q[m]=(1-lr)*q[m]+lr*rew[m]/cnt[m]
            prob=pmin/len(ops)*len(ops)*0+pmin+(1-len(ops)*pmin)*q/q.sum() if q.sum()>0 else np.ones(len(ops))/len(ops)
            prob=prob/prob.sum()
        X,F=select(np.vstack([X,C]),np.vstack([F,FC]),N); g+=1
    return dict(ops=ops,prob=prob,gen=g,nlow=nlow,div_min=float(np.min(divs)) if divs else np.nan)

ALGS={'Hibrida':lambda P,b,r: run_hybrid(P,b,r),
 'Hibrida-tanpa-masker':lambda P,b,r: run_hybrid(P,b,r,use_mask=False),
 'Hibrida-tanpa-AOS':lambda P,b,r: run_hybrid(P,b,r,use_aos=False),
 'Hibrida-tanpa-kontrol-keragaman':lambda P,b,r: run_hybrid(P,b,r,use_div=False),
 'Hibrida-tanpa-arsip':lambda P,b,r: run_hybrid(P,b,r,use_arch=False),
 'NSGA-II':run_nsga2,'MOPSO-biner':run_mopso,'Acak':run_random}

def one_run(args):
    alg,target,seed,budget=args
    P=Problem('tabel_fitur.csv',target,seed=0); rng=np.random.default_rng(1000+seed)
    info=ALGS[alg](P,budget,rng)
    K=list(P.cache.keys()); X=np.array([np.frombuffer(k,dtype=bool) for k in K]); F=np.array([P.cache[k] for k in K])
    NX,NF=nondom(X,F)
    return dict(alg=alg,target=target,seed=seed,nevals=P.nevals,X=NX,F=NF,info=info)
