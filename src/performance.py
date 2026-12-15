"""Condensed performance QP specified by the paper. No safety decision is made here."""
import numpy as np
import scipy.linalg as la
from scipy import sparse
import osqp
TAUS=(.30,.62,.45,.75,.53)
# R8 design parameters, position (m), speed (m/s) and acceleration (m/s^2) reserves.
RESERVES=((1.607125601521942,.9280059631041442,1.3834984716118317),
 (.8011822784850007,.44590263436984684,.7302232157693164),
 (1.0895937238418194,.6193566237951352,.9640893407092074),
 (.6173933091677799,.33774397773444165,.5743305034766967),
 (.9313395686088054,.5244526211729192,.8358631860771528))
def spec(i):
    mass=(24000.,36000.,28000.,40000.,32000.)[i%5];force=230000.+10000.*(i%2)
    return (TAUS[i%5],min((.47+.015*(i%3))*9.81,.84*force/mass)-9.81*.005,min(.8*9.81,force/(.85*mass))+9.81*.005)
def front_reserve(i,g,v,ts):
    tau,_,b=spec(i);a=-8.;q=-b-.025
    tau+=.035 if q>=a else -.035
    def vel(t):return v+q*t+(a-q)*tau*(-np.expm1(-t/tau))
    lo=0.;hi=ts[-1]
    if vel(hi)<0:
        for _ in range(40):
            mid=(lo+hi)*.5
            if vel(mid)>0:lo=mid
            else:hi=mid
        ts=np.minimum(ts,lo)
    return g+v*ts+q*ts**2/2+(a-q)*tau*(ts+tau*np.expm1(-ts/tau))
class Performance:
    def __init__(self,i):
        self.i=i;tau,self.brake,_=spec(i);self.res=RESERVES[i%5];self.t=np.arange(1,21)*.1
        M=np.array([[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,-1/tau,1/tau],[0.,0.,0.,0.]])
        Z=la.expm(.1*M);A=Z[:3,:3];b=Z[:3,3:]
        terminal=la.solve_discrete_are(A,b,np.diag([.35,1.2,.25]),np.array([[.6]]))
        self.S=np.vstack([np.linalg.matrix_power(A,k) for k in range(1,21)])
        self.T=np.zeros((60,20));col=np.vstack((b,self.S[:-3]@b)).ravel()
        for j in range(20):self.T[3*j:,j]=col[:60-3*j]
        Q=np.diag([0.,1.2,.25])+.35*np.outer([1.,1.6,0.],[1.,1.6,0.])
        self.W=self.T.T@la.block_diag(*([Q]*19+[terminal]))
        D=np.eye(20)-np.eye(20,k=-1)
        H=2*(self.W@self.T+.6*np.eye(20)+.12*D.T@D)
        self.C=np.vstack([np.eye(20),self.T[1::3],self.T[::3]])
        self.solver=osqp.OSQP()
        self.solver.setup(P=sparse.csc_matrix(np.triu(H)),q=np.zeros(20),A=sparse.csc_matrix(self.C),
            l=np.full(60,-np.inf),u=np.full(60,np.inf),verbose=False,eps_abs=2e-5,eps_rel=2e-5,
            max_iter=1500,polishing=False,time_limit=1e6)
    def solve(self,g,rel,v,a,previous):
        vp=max(0.,v+rel);base=self.S@np.array([0.,v,a]);hp,hv,hu=self.res
        err=base.reshape(-1,3).copy();err[:,0]-=g+vp*self.t-4.-1.6*vp;err[:,1]-=vp
        lin=2*self.W@err.ravel();lin[0]-=.24*previous
        pred=front_reserve(self.i-1,g-.12,max(0.,v+rel-.075),self.t)
        lo=np.r_[np.full(20,-self.brake+hu),hv-base[1::3],np.full(20,-np.inf)]
        hi=np.r_[np.full(20,1.8-hu),32-hv-base[1::3],pred-4.-hp-base[::3]]
        if np.any(lo>hi):return None
        self.solver.update(q=lin,l=lo,u=hi)
        z=self.solver.solve(raise_error=False)
        if z.x is None or z.info.status_val not in (1,2):return None
        y=self.C@z.x
        return z.x[:14].copy() if max(np.max(y-hi),np.max(lo-y))<=.002 else None
