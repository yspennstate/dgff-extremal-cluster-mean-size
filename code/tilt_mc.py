# pinned DGFF with drift X = phi + alpha*a on D_R\{0}.
# Tests (i) Var D = 1, Cov(D, X_x)=1 (x!=0) exactly; (ii) tilt identity P(A_R(h))/p_R = E_{nu_R} e^{hD-h^2/2};
# (iii) finite-R rerooting sum S_R(h)=E_{nu_R} sum_z e^{-alpha X_z}1{X_z<=h} vs B_R(h); (iv) growth of B_R and mean count.
import numpy as np, sys, time
from scipy.integrate import quad
g=2/np.pi; alpha=2/np.sqrt(g)
def a_pk(x1,x2):
    x1,x2=abs(x1),abs(x2)
    if x1==0 and x2==0: return 0.0
    if x2<x1: x1,x2=x2,x1   # use exponential decay in the larger coordinate
    f=lambda th: (1-np.exp(-x2*np.arccosh(2-np.cos(th)))*np.cos(x1*th))/np.sinh(np.arccosh(2-np.cos(th)))
    # integrand singular ~ 1/th near 0 but numerator vanishes: fine
    v,_=quad(f,0,np.pi,limit=400,epsabs=1e-12,epsrel=1e-12)
    return 2*v/np.pi
print("a(1,0)=",a_pk(1,0),"a(1,1)=",a_pk(1,1),"4/pi=",4/np.pi,"a(2,0)=",a_pk(2,0),"4-8/pi=",4-8/np.pi,flush=True)
print("a(30,40)-g log 50 =",a_pk(30,40)-g*np.log(50)," c0=(2*euler+log 8)/pi=",(2*np.euler_gamma+np.log(8))/np.pi,flush=True)
R=int(sys.argv[1]); S=int(sys.argv[2]); rng=np.random.default_rng(int(sys.argv[3]))
M=2*R
A=np.zeros((M+1,M+1))
for i in range(M+1):
    for j in range(i,M+1):
        A[i,j]=A[j,i]=a_pk(i,j)
pts=[(i,j) for i in range(-R,R+1) for j in range(-R,R+1) if (i,j)!=(0,0)]
P=np.array(pts); n=len(P)
ax=A[np.abs(P[:,0]),np.abs(P[:,1])]
dx=np.abs(P[:,None,0]-P[None,:,0]); dy=np.abs(P[:,None,1]-P[None,:,1])
C=ax[:,None]+ax[None,:]-A[dx,dy]; del dx,dy
L=np.linalg.cholesky(C)
nb=[pts.index(e) for e in [(1,0),(-1,0),(0,1),(0,-1)]]
w=np.zeros(n); w[nb]=0.25
print("Var D =",w@C@w,"  max|Cov(D,X_x)-1| =",np.abs(C@w-1).max(),flush=True)
del C
mean=alpha*ax
hs=[0.25,0.5,1.0,1.5,2.0,2.5,3.0]
cntA={h:0 for h in hs}; cnt0=0; tilt={h:0.0 for h in hs}; S_={h:0.0 for h in hs}; F_={h:0.0 for h in hs}
t=time.time(); B=2000
for b in range(S//B):
    X=mean[None,:]+rng.standard_normal((B,n))@L.T
    mn=X.min(1)
    for h in hs: cntA[h]+=np.count_nonzero(mn>=-h)
    ok=mn>=0; Xo=X[ok]; cnt0+=ok.sum()
    D=Xo[:,nb].mean(1)-alpha
    for h in hs:
        tilt[h]+=np.exp(h*D-h*h/2).sum()
        S_[h]+=(1+(np.exp(-alpha*Xo)*(Xo<=h)).sum(1)).sum()   # +1 for the pin z=0
        F_[h]+=(1+(Xo<=h).sum(1)).sum()
print(f"R={R} n={n} samples={S} p_R={cnt0/S:.4f} time={time.time()-t:.0f}s")
for h in hs:
    BR=cntA[h]/cnt0
    print(f"  h={h}: B_R(h)=P(A_R(h))/p_R={BR:.4f}  tilt E[e^(hD-h^2/2)|A]={tilt[h]/cnt0:.4f}  rerooting S_R(h)={S_[h]/cnt0:.4f}  E f_h={F_[h]/cnt0:.3f}  e^(-alpha h)E f_h={F_[h]/cnt0*np.exp(-alpha*h):.4f}",flush=True)
