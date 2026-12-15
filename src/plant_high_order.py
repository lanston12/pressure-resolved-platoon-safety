"""Independent ten-state longitudinal plant. No certifier/model-bound imports.

x=[p,v,z_f,z_r,omega_f,omega_r,xi_f,xi_r,n_f,d_actual].
Axle forces use passive Dahl bristles, not the certificate's min-force graph.
Normal loads sum exactly to m*g*cos(theta). No tire/pressure reset at a stop.
The unilateral no-reverse parking constraint removes, never adds, kinetic energy.
"""
import numpy as np
from numba import njit

@njit(cache=True)
def clip(x,lo,hi):return min(hi,max(lo,x))

@njit(cache=True)
def constants(phase):
    # Illustrative equivalent two-axle truck, not a measured production calibration.
    mass=16000.*(1+.06*np.sin(phase));radius=.5
    jf=115.*(1+.1*np.sin(phase));jr=210.*(1+.1*np.cos(phase))
    stiff=1.2e6; pitch_tau=.10; drive_tau=.12
    return mass,radius,jf,jr,stiff,pitch_tau,drive_tau

@njit(cache=True)
def initial_state(p,v,zf,zr,q,phase,d=0.):
    m,r,jf,jr,k,pt,td=constants(phase);G=9.81*np.sqrt(1-q[9]**2)
    # Mechanically preloaded rolling initial state (wheel inertia included).
    a=0.;nf=q[2]*G
    for _ in range(80):
        nf=q[2]*G-q[3]*a
        ff=max(-q[4]*m*nf,min(q[4]*m*nf,m*(.5*d-q[0]*q[1]*zf)-jf*a/(r*r)))
        fr=max(-q[4]*m*(G-nf),min(q[4]*m*(G-nf),m*(.5*d-q[0]*(1-q[1])*zr)-jr*a/(r*r)))
        new=(ff+fr)/m-q[7]-q[8]*v*v-9.81*q[9]
        a=.5*(a+new)
    return np.array([p,v,zf,zr,v/r,v/r,ff/k,fr/k,nf,d])

@njit(cache=True)
def diagnostics(t,x,u,q,phase):
    m,r,jf,jr,k,pt,td=constants(phase);p,v,zf,zr,wf,wr,ef,er,nf,d=x
    G=9.81*np.sqrt(1-q[9]**2);nr=G-nf;mu=q[4]
    # Bristle-rate damping, with friction projection. For |k*xi|<=cap,
    # dot(xi)*slip>=0; this parallel element is dissipative, including saturation.
    sf=r*wf-v;sr=r*wr-v
    df=sf-abs(sf)*k*ef/max(1.,mu*m*nf)
    dr=sr-abs(sr)*k*er/max(1.,mu*m*nr)
    ff=clip(k*ef+18000.*df,-mu*m*nf,mu*m*nf)
    fr=clip(k*er+18000.*dr,-mu*m*nr,mu*m*nr)
    resist=q[7]+q[8]*v*v+9.81*q[9]
    a=(ff+fr)/m-resist+q[10]*np.sin(.9*t+phase)
    # Positive road reaction is parking/no-reverse complementarity at v=0.
    a_projected=max(0.,a) if v<=0 else a
    slipf=r*wf-v;slipr=r*wr-v
    return np.array([a_projected,a,ff,fr,m*nf,m*nr,slipf,slipr,
                     .5*m*v*v+.5*jf*wf*wf+.5*jr*wr*wr+.5*k*(ef*ef+er*er)])

@njit(cache=True)
def physical_rhs(t,x,u,q,phase):
    m,r,jf,jr,k,pt,td=constants(phase);p,v,zf,zr,wf,wr,ef,er,nf,d=x
    c,dc=u;G=9.81*np.sqrt(1-q[9]**2);D=diagnostics(t,x,u,q,phase)
    bf=m*r*q[0]*q[1]*zf;br=m*r*q[0]*(1-q[1])*zr
    # Four-wheel equivalent drive distribution; drive is wheel torque / (m*r).
    tf=m*r*.5*d-bf-r*D[2];tr=m*r*.5*d-br-r*D[3]
    af=tf/jf if wf>0 else max(0.,tf/jf)
    ar=tr/jr if wr>0 else max(0.,tr/jr)
    pf=0. if abs(c-zf)<=.003 else clip((c-zf)/(q[5]*(1.12 if c>zf else .88)),-4.,4.)
    pr=0. if abs(c-zr)<=.003 else clip((c-zr)/(q[6]*(1.12 if c>zr else .88)),-2.,2.)
    # Dahl friction: F*w - d(k*xi^2/2)/dt >= 0 for fixed positive load.
    exf=D[6]-abs(D[6])*k*ef/max(1.,q[4]*m*nf)
    exr=D[7]-abs(D[7])*k*er/max(1.,q[4]*m*(G-nf))
    target=q[2]*G-q[3]*D[1]
    return np.array([max(0.,v),D[0],pf,pr,af,ar,exf,exr,(target-nf)/pt,(dc-d)/td])

@njit(cache=True)
def truth_step(t,x,u,q,phase,h):
    # 0.5 ms RK4 substeps resolve tire/wheel transients. Projection dissipates energy.
    n=max(1,int(np.ceil(h/.0005-1e-10)));ds=h/n;y=x.copy()
    m,r,jf,jr,k,pt,td=constants(phase);G=9.81*np.sqrt(1-q[9]**2)
    for j in range(n):
        tt=t+j*ds
        a=physical_rhs(tt,y,u,q,phase);b=physical_rhs(tt+ds/2,y+ds*a/2,u,q,phase)
        c=physical_rhs(tt+ds/2,y+ds*b/2,u,q,phase);d=physical_rhs(tt+ds,y+ds*c,u,q,phase)
        z=y+ds*(a+2*b+2*c+d)/6
        if z[1]<0:
            stop=min(ds,y[1]/max(1e-12,-a[1]));z[0]=y[0]+max(0.,y[1]*stop+.5*a[1]*stop*stop);z[1]=0.
        z[4]=max(0.,z[4]);z[5]=max(0.,z[5])
        z[2]=clip(z[2],0.,1.);z[3]=clip(z[3],0.,1.)
        z[8]=clip(z[8],.01*G,.99*G);z[9]=clip(z[9],0.,2.5)
        z[6]=clip(z[6],-q[4]*m*z[8]/k,q[4]*m*z[8]/k)
        z[7]=clip(z[7],-q[4]*m*(G-z[8])/k,q[4]*m*(G-z[8])/k)
        y=z
    return y

@njit(cache=True)
def schedule(q,x,U,h,T,phase):
    N=int(np.ceil(T/h));out=np.zeros((N+1,22));j=0
    for it in range(N+1):
        t=it*h
        while j+1<len(U) and U[j+1,0]<=t+1e-10:j+=1
        out[it,0]=t;out[it,1:11]=x;out[it,11:13]=U[j,1:3]
        out[it,13:]=diagnostics(t,x,U[j,1:3],q,phase)
        if it<N:x=truth_step(t,x,U[j,1:3],q,phase,h)
    return out
