# Independent check of the finite-volume identities. 1 core.
import numpy as np, sys, time
rng=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 1)
M=2048
th=(np.arange(M)+0.5)*2*np.pi/M-np.pi
T1,T2=np.meshgrid(th,th,indexing='ij')
den=1-(np.cos(T1)+np.cos(T2))/2
F=np.fft.fft2(1/den)/M**2   # careful: compute a(x)=mean[(1-cos(x.th))/den]
# shift: th = 2pi k/M + c ; cos(x.th) = Re e^{i x.th}; use direct sum with phases
w=1/den
L=40
a=np.zeros((2*L+1,2*L+1))
mean0=w.mean()
# compute via separable cos: a(x1,x2)=mean0-mean(w*cos(x1 t1+x2 t2)); w symmetric => = mean0 - mean(w cos x1t1 cos x2t2)
C1=np.cos(np.outer(np.arange(L+1),th))  # (L+1,M)
G=C1@w@C1.T/M**2    # G[i,j]=mean(w cos(i t1) cos(j t2))
A=mean0-G
for i in range(-L,L+1):
  for j in range(-L,L+1):
    a[i+L,j+L]=A[abs(i),abs(j)]
def ak(x,y): return a[x+L,y+L]
print("a(1,0)=",ak(1,0)," a(1,1)=",ak(1,1),4/np.pi," a(2,0)=",ak(2,0),4-8/np.pi, " a(10,0)-(2/pi)log10-(2*0.5772156649+np.log(8))/pi=", ak(10,0)-(2/np.pi)*np.log(10)-(2*0.5772156649+np.log(8))/np.pi)
del T1,T2,den,F,w
g=2/np.pi; alpha=2/np.sqrt(g)
def sites(R):
  return [(i,j) for i in range(-R,R+1) for j in range(-R,R+1) if (i,j)!=(0,0)]
def chol(S):
  n=len(S); X=np.array(S)
  dx=X[:,0][:,None]-X[:,0][None,:]; dy=X[:,1][:,None]-X[:,1][None,:]
  av=a[X[:,0]+L,X[:,1]+L]
  C=av[:,None]+av[None,:]-a[dx+L,dy+L]
  return np.linalg.cholesky(C), alpha*av
# exact Var D, Cov(D,phi_x)
S=sites(5); idx={s:k for k,s in enumerate(S)}
X=np.array(S); dx=X[:,0][:,None]-X[:,0][None,:]; dy=X[:,1][:,None]-X[:,1][None,:]
av=a[X[:,0]+L,X[:,1]+L]; C=av[:,None]+av[None,:]-a[dx+L,dy+L]
nb=[idx[e] for e in [(1,0),(-1,0),(0,1),(0,-1)]]
v=np.zeros(len(S)); v[nb]=0.25
print("Var D=",v@C@v," Cov(D,phi_x) min/max over x!=0:",(C@v).min(),(C@v).max())
mode=sys.argv[1]
def sample(Lc,mu,n):
  return (rng.standard_normal((n,Lc.shape[0]))@Lc.T)+mu
if mode=="ident":
  R=6; S=sites(R+2); idx={s:k for k,s in enumerate(S)}; Lc,mu=chol(S)
  inR=np.array([max(abs(s[0]),abs(s[1]))<=R for s in S])
  nb=[idx[e] for e in [(1,0),(-1,0),(0,1),(0,-1)]]
  hs=[0.5,1.0,2.0]; zs=[(1,0),(1,1),(2,1)]
  acc={}; N=0; t0=time.time()
  for it in range(int(sys.argv[3]) if len(sys.argv)>3 else 40):
    Xs=sample(Lc,mu,50000); N+=len(Xs)
    mR=Xs[:,inR].min(1); A0=mR>=0
    D=Xs[:,nb].mean(1)-alpha
    for h in hs:
      acc.setdefault(('PA',h),0); acc[('PA',h)]+=np.sum(mR>=-h)
      acc.setdefault(('tilt',h),0); acc[('tilt',h)]+=np.sum(np.exp(h*D-h*h/2)*A0)
      for z in zs:
        Xz=Xs[:,idx[z]]
        acc.setdefault(('L',h,z),0); acc[('L',h,z)]+=np.sum(np.exp(-alpha*Xz)*(Xz<=h)*A0)
        # RHS: -z minimizes D_R - z (incl. origin where X=0)
        sh=np.array([max(abs(s[0]+z[0]),abs(s[1]+z[1]))<=R for s in S])  # s in D_R - z
        m=Xs[:,sh].min(1); m=np.minimum(m,0.0) if max(abs(z[0]),abs(z[1]))<=R else m
        mz=-np.array(z); Xm=Xs[:,idx[tuple(mz)]]
        ok=(Xm<=m)&(Xm>=-h)
        acc.setdefault(('Rr',h,z),0); acc[('Rr',h,z)]+=np.sum(ok)
    acc.setdefault('p',0); acc['p']+=A0.sum()
  p=acc['p']/N; print("R=",R,"N=",N,"p_R=",p,"time",time.time()-t0)
  for h in hs:
    print(f"h={h}: P(A_R(h))/N={acc[('PA',h)]/N:.6f}  E[e^(hD-h^2/2);A0]/N={acc[('tilt',h)]/N:.6f}")
    for z in zs:
      print(f"   z={z}: LHS(4)={acc[('L',h,z)]/N:.6f}  RHS(4)={acc[('Rr',h,z)]/N:.6f}")
if mode=="shape":
  R=int(sys.argv[3]); Ntot=int(sys.argv[4])
  S=sites(R); Lc,mu=chol(S); idx={s:k for k,s in enumerate(S)}
  nb=[idx[e] for e in [(1,0),(-1,0),(0,1),(0,-1)]]
  hs=np.arange(0,6.01,0.5); cnt=np.zeros(len(hs)); tl=np.zeros(len(hs)); N=0
  bs=max(1000,int(2e7/len(S)))
  while N<Ntot:
    Xs=sample(Lc,mu,bs); N+=bs
    mR=Xs.min(1); D=Xs[:,nb].mean(1)-alpha; A0=mR>=0
    for k,h in enumerate(hs):
      cnt[k]+=np.sum(mR>=-h); tl[k]+=np.sum(np.exp(h*D-h*h/2)*A0)
  B=cnt/cnt[0]; Bt=tl/cnt[0]
  print("R",R,"N",N,"p_R",cnt[0]/N)
  for k,h in enumerate(hs):
    print(f"h={h:.1f} B_R={B[k]:.4f} tiltB={Bt[k]:.4f} B/(1+h)={B[k]/(1+h):.4f}" + (f" d2logB={np.log(B[k+1])-2*np.log(B[k])+np.log(B[k-1]):.4f}" if 0<k<len(hs)-1 else ""))
