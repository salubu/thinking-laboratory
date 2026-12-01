"""Reproduce the numerical tables. Python 3 + NumPy; --max-k 24 ~ 300 MB RAM."""
import argparse, csv, math
from pathlib import Path
import numpy as np

C2=0.6601618158468696

def sieve(n):
    p=np.ones(n+1,dtype=bool); p[:2]=False
    for k in range(2,math.isqrt(n)+1):
        if p[k]: p[k*k::k]=False
    return p

def dyadic(k, prime):
    n=2**k; f=np.zeros(n); idx=np.flatnonzero(prime[:n]);idx=idx[idx>2];f[idx]=np.log(idx); M=f.sum(); g=f; levels=[]
    for j in range(k,0,-1):
        q=2**j; levels.append((q//2)*np.dot(g[1::2],g[:0:-2])/M**2)
        if j>1:g=g[:q//2]+g[q//2:]
    count=int(np.count_nonzero(prime[3:n//2+1:2]&prime[n-3:n//2-1:-2]))
    # for dyadic n >= 8, n/2 is even, so there is no diagonal prime pair
    return count,levels

def central(n,prime,small_primes):
    idx=np.flatnonzero(prime[n//3+1:(2*n+2)//3])+n//3+1
    idx=idx[(3*idx>n)&(3*idx<2*n)]
    m=n-idx; gold=int(prime[m].sum()); cs=[]
    for eps in [.10,.05,.02]:
        z=n**(.5-eps); mask=np.ones(len(m),dtype=bool)
        for p in small_primes[small_primes<=z]:mask &= m%p!=0
        cs.append(int((mask&~prime[m]).sum()))
    a=.1; mask=np.ones(len(m),dtype=bool)
    for p in small_primes[small_primes<=n**a]:mask &= m%p!=0
    rough=m[mask]; S=len(rough); moments=np.zeros(11); spec=[];weights=[]
    for val in rough:
        rem=int(val); l=math.log(rem)
        for p in small_primes:
            p=int(p)
            if p*p>rem:break
            while rem%p==0:
                t=math.log(p)/l;spec.append(t);weights.append(t);rem//=p
        if rem>1:
            t=math.log(rem)/l;spec.append(t);weights.append(t)
    t=np.array(spec);w=np.array(weights)
    moments=np.array([np.sum(w*t**j) for j in range(11)])
    lower=[]
    for k in range(1,6):
        c=np.zeros(k+1);c[k]=1;den=np.polynomial.chebyshev.chebval(1/(1-2*a),c);error=den**-2
        B=np.sum(w*(np.polynomial.chebyshev.chebval((2*t-1)/(1-2*a),c)/den)**2)
        lower.append(max(0,math.floor((B-error*S)/(1-error)+1e-8)))
    return gold,cs,S,lower,moments

def model(r):
    m=2**r; h=np.ones(2*m)
    for p in np.flatnonzero(sieve(2*m))[1:]:h[p::p]*=(p-1)/(p-2)
    t=np.arange(1,2*m); L=C2*np.dot(np.minimum(t,2*m-t),h[1:])/m**2
    return float(L)

def main():
    p=argparse.ArgumentParser();p.add_argument('--max-k',type=int,default=24);p.add_argument('--out',type=Path,default=Path(__file__).parent/'data');a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    prime=sieve(max(2**a.max_k,1000002)); sp=np.flatnonzero(prime[:1001]);
    with (a.out/'dyadic.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['k','N','unordered_pairs',*[f'C_k_minus_{r}' for r in range(8)]])
        for k in range(3,a.max_k+1):
            c,l=dyadic(k,prime);w.writerow([k,2**k,c,*l[:8]])
    with (a.out/'model.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['r','L_r','2^r*(1-L_r)']);
        for r in range(15):
            l=model(r);w.writerow([r,l,2**r*(1-l)])
    with (a.out/'central.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['N','ordered_goldbach','composites_eps_0.10','composites_eps_0.05','composites_eps_0.02','rough_a_0.1',*[f'filter_degree_{2*k}' for k in range(1,6)],*[f'M_{j}' for j in range(11)]])
        for n in [100000,100002,1000000,1000002]:
            g,c,S,l,m=central(n,prime,sp);w.writerow([n,g,*c,S,*l,*m])
if __name__=='__main__':main()
