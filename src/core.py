"""Aggregate-model analytical pressure/net-force enclosures and independent physical generator.

No personal_reference or test-truth parameters are accepted by certify().
State: displacement, nonnegative speed, normalized front/rear pressure.
Parameter rows: K, share, lambda, eta, mu, tau_f, tau_r, roll, drag, grade, disturbance.
K is effective brake force / mass [m/s^2]; drag is rho Cd A/(2m) [1/m].
"""
import os,sys
from pathlib import Path
P=Path(__file__).resolve().parents[1]
from contract import CLOCK
from momentum import certify_dynamic as certify, horizon as dynamic_horizon
P=Path(os.environ.get('PLATOON_OUTPUT',str(P/'outputs')))
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from numba import njit

@njit(cache=True)
def pressure(z,c,lo,hi,h,upper):
    tau=(lo if c>=z else hi) if upper else (hi if c>=z else lo)
    return c+(z-c)*np.exp(-h/tau)

@njit(cache=True)
def mul(a,b,c,d):
    return min(a*c,a*d,b*c,b*d),max(a*c,a*d,b*c,b*d)

@njit(cache=True)
def force_bounds(zfl,zfu,zrl,zru,dl,du,b,rect=False):
    K0,K1=b[0];s0,s1=b[1];l0,l1=b[2];e0,e1=b[3];m0,m1=b[4]
    G0=9.81*np.sqrt(1-max(b[9,0]**2,b[9,1]**2));G1=9.81
    r0,r1=b[7]; df0=K0*s0*zfl;df1=K1*s1*zfu
    dr0=K0*(1-s1)*zrl;dr1=K1*(1-s0)*zru
    x0,x1=mul(e0,e1,r0-du,r1-dl)
    if rect:
        nf0=l0*G0+x0;nf1=l1*G1+e1*min(K1,m1*G1)+x1
        nr0=(1-l1)*G0-e1*min(K1,m1*G1)-x1;nr1=(1-l0)*G1-x0
        return min(df0,m0*max(0,nf0))+min(dr0,m0*max(0,nr0)),min(df1,m1*max(0,nf1))+min(dr1,m1*max(0,nr1))
    # Exact four-branch common-force root; interval extension of each branch.
    a0=df0+dr0;a1=df1+dr1
    n20,n21=mul(m0,m1,(1-l1)*G0-x1,(1-l0)*G1-x0)
    n30,n31=mul(m0,m1,l0*G0+x0,l1*G1+x1)
    q20=(df0+n20)/(1+m1*e1);q21=(df1+n21)/(1+m0*e0)
    q30=(dr0+n30)/(1-m0*e0);q31=(dr1+n31)/(1-m1*e1)
    return max(0,min(a0,q20,q30,m0*G0)),max(0,min(a1,q21,q31,m1*G1))

@njit(cache=True)
def net_bounds(zfl,zfu,zrl,zru,dl,du,b):
    K0,K1=b[0];s0,s1=b[1];l0,l1=b[2];e0,e1=b[3];m0,m1=b[4]
    G0=9.81*np.sqrt(1-max(b[9,0]**2,b[9,1]**2));G1=9.81
    y0=dl-b[7,1];y1=du-b[7,0]
    L1=y0-K1*max(s0*zfu+(1-s0)*zru,s1*zfu+(1-s1)*zru)
    U1=y1-K0*min(s0*zfl+(1-s0)*zrl,s1*zfl+(1-s1)*zrl)
    L2=np.inf;U2=-np.inf;L3=np.inf;U3=-np.inf
    for mu in (m0,m1):
        for eta in (e0,e1):
            L2=min(L2,(y0-K1*s1*zfu-mu*(1-l0)*G1)/(1+mu*eta))
            U2=max(U2,(y1-K0*s0*zfl-mu*(1-l1)*G0)/(1+mu*eta))
            L3=min(L3,(y0-K1*(1-s0)*zru-mu*l1*G1)/(1-mu*eta))
            U3=max(U3,(y1-K0*(1-s1)*zrl-mu*l0*G0)/(1-mu*eta))
    return max(L1,L2,L3,y0-m1*G1),max(U1,U2,U3,y1-m0*G0)

@njit(cache=True)
def projected(v,a,h):
    if a<0 and v+a*h<0:
        return v*v/(-2*a),0.
    return max(0,v*h+.5*a*h*h),max(0,v+a*h)

@njit(cache=True)
def reachable(box,init,cmd,h,rect=False,net=False):
    n=len(cmd); out=np.zeros((n+1,10));out[0]=init
    for j in range(n):
        sl,su,vl,vu,zfl,zfu,zrl,zru,dsl,dsu=out[j]
        cl,cu,dl,du=cmd[j]
        cl=max(0.,cl-.003);cu=min(1.,cu+.003)
        dnextlo=pressure(dsl,dl,.08,.16,h,False);dnexthi=pressure(dsu,du,.08,.16,h,True)
        dl=min(dsl,dnextlo);du=max(dsu,dnexthi)
        tf0,tf1=box[5];tr0,tr1=box[6]
        if rect:tf0=min(tf0,tr0);tf1=max(tf1,tr1);tr0=tf0;tr1=tf1
        fl=pressure(zfl,cl,tf0,tf1,h,False);fu=pressure(zfu,cu,tf0,tf1,h,True)
        rl=pressure(zrl,cl,tr0,tr1,h,False);ru=pressure(zru,cu,tr0,tr1,h,True)
        # Pressure hull includes every instant in the complete time cell.
        if not net:blo,bhi=force_bounds(min(zfl,fl),max(zfu,fu),min(zrl,rl),max(zru,ru),dl,du,box,rect)
        vcellhi=vu+4*h
        A=min(box[0,1],9.81*box[4,1])+box[7,1]+box[8,1]*vcellhi*vcellhi+9.81*max(abs(box[9,0]),abs(box[9,1]))+max(abs(box[10,0]),abs(box[10,1]))
        vcelllo=max(0,vl-A*h)
        if net:
            nl,nu=net_bounds(min(zfl,fl),max(zfu,fu),min(zrl,rl),max(zru,ru),dl,du,box)
            al=nl-box[8,1]*vcellhi*vcellhi-9.81*box[9,1]+box[10,0]
            au=nu-box[8,0]*vcelllo*vcelllo-9.81*box[9,0]+box[10,1]
        else:
            al=dl-bhi-box[7,1]-box[8,1]*vcellhi*vcellhi-9.81*box[9,1]+box[10,0]
            au=du-blo-box[7,0]-box[8,0]*vcelllo*vcelllo-9.81*box[9,0]+box[10,1]
        dslo,vlo=projected(vl,al,h);dshi,vhi=projected(vu,au,h)
        out[j+1]=np.array([sl+dslo,su+dshi,vlo,vhi,fl,fu,rl,ru,dnextlo,dnexthi])
    return out

def valid_box(b):
    if np.shape(b)!=(11,2) or not np.isfinite(b).all() or np.any(b[:,0]>b[:,1]):return False
    K,s,l,e,mu,tf,tr,r,d,g,w=b
    G=9.81*np.sqrt(1-max(abs(g))**2) if max(abs(g))<.2 else 0
    return bool(K[0]>0 and K[1]<=8 and 0<s[0]<=s[1]<1 and 0<l[0]<=l[1]<1 and e[0]>=0 and 0<mu[0]<=mu[1]<=.9
                and mu[1]*e[1]<.8 and min(tf[0],tr[0])>0 and r[0]>=0 and d[0]>=0 and w[0]<=0<=w[1]
                and 2.5-r[0]-9.81*g[0]+w[1]<=4
                and 2.5<=mu[0]*G
                and l[0]*G-e[1]*2.5>0 and (1-l[1])*G-e[1]*(min(K[1],mu[1]*9.81)+r[1])>0)

def split_boxes(b,depth):
    # Fixed parameters only. mu, grade and pressure time constants may vary in time.
    nodes=[b.copy()];levels=[nodes]
    for d in range(depth):
        axis=(1,2,0,3)[d%4];new=[]
        for box in nodes:
            mid=box[axis].mean();left=box.copy();right=box.copy()
            left[axis,1]=mid;right[axis,0]=mid;new.extend([left,right])
        nodes=new;levels.append(nodes)
    return levels

def depth_of(method):
    if method in ('rect','coupled'):return 0
    if method.startswith('split'):return int(method[5:])
    if method.startswith('net'):return int(method[3:])
    raise ValueError('unknown enclosure method')

def enclosure(b,init,cmd,h,method):
    net=method.startswith('net');depth=depth_of(method)
    parent=reachable(b,init,cmd,h,method=='rect',net)
    for nodes in split_boxes(b,depth)[1:]:
        seq=[reachable(bb,init,cmd,h,False,net) for bb in nodes]
        lo=np.min(np.stack(seq)[:,:,::2],axis=0);hi=np.max(np.stack(seq)[:,:,1::2],axis=0)
        parent[:,::2]=np.maximum(parent[:,::2],lo);parent[:,1::2]=np.minimum(parent[:,1::2],hi)
    return parent


def stopping_horizon(b,init,prefix_end):
    blo,_=force_bounds(.95,.95,.95,.95,0.,0.,b,False)
    dec=blo+b[7,0]+9.81*b[9,0]-b[10,1]-.05
    if dec<=0:return None
    settle=max(max(b[5,1],b[6,1])*np.log(1/(.05-.003)),.16*np.log(2.5/.05))
    return prefix_end+settle+(init[3]+4*(prefix_end+settle))/dec+.1

@njit(cache=True)
def command_kernel(horizon,h,a,delay):
    n=int(np.ceil(horizon/h));cmd=np.empty((n,4))
    for j in range(n):
        t=j*h;te=(j+1)*h;cl=2.;cu=-1.;dl=1e9;du=-1.
        for k in range(len(a)):
            enter=-np.inf if k==0 else a[k,0]+delay[0]
            leave=np.inf if k+1==len(a) else a[k+1,0]+delay[1]
            if enter<=te+1e-12 and leave>=t-1e-12:
                cl=min(cl,a[k,1]);cu=max(cu,a[k,1]);dl=min(dl,a[k,2]);du=max(du,a[k,2])
        cmd[j]=np.array([cl,cu,dl,du])
    return cmd

def make_commands(horizon,h,changes,delay=(0.,0.)):
    """changes=(nominal time,c,d); each entry independently lies in [time+lo,time+hi].
    Initial row time must be negative or zero and is already effective. All
    commands whose possible residence overlaps the full cell are enumerated.
    """
    a=np.asarray(changes,float)
    if len(a)==0 or a[0,0]>0 or np.any(np.diff(a[:,0])<0):raise ValueError('invalid_history')
    return command_kernel(horizon,h,a,np.array(delay))

def certify_aggregate(bf,bp,xf,xp,commands,prefix_end,gap=1e9,method='split1',h=.04,prelude=None,trace=False):
    try:
        a=np.asarray(commands,float)
        ok=CLOCK.validate(a,prefix_end,prelude)
    except (ValueError,TypeError,IndexError):ok=False
    if not ok or not np.isfinite(gap) or not np.isfinite(h) or h<=0:
        return dict(status='UNKNOWN',reason='invalid_history_or_braking_suffix',closure=np.inf,margin=-np.inf)
    if not(valid_box(bf) and valid_box(bp)):
        return dict(status='UNKNOWN',reason='parameter_domain',closure=np.inf,margin=-np.inf)
    for x in [xf,xp]:
        if len(x)!=10 or not np.isfinite(x).all() or np.any(x[::2]>x[1::2]) or np.any(x[:2]!=0) or x[2]<0 or np.any(x[4:]<0) or np.any(x[4:8]>1) or np.any(x[8:]>2.5):
            return dict(status='UNKNOWN',reason='information_empty_or_invalid',closure=np.inf,margin=-np.inf)
    horizon=stopping_horizon(bf,xf,prefix_end)
    if horizon is None:return dict(status='UNKNOWN',reason='no_finite_stop_bound',closure=np.inf,margin=-np.inf)
    if any(c<0 or c>1 or d<0 or d>2.5 for _,c,d in commands):
        return dict(status='UNKNOWN',reason='unmodelled_command',closure=np.inf,margin=-np.inf)
    fc=make_commands(horizon,h,commands,(CLOCK.physical_min,CLOCK.latest))
    if prelude is not None:
        cap,cl,cu,dl,du=prelude
        mask=np.arange(len(fc))*h<=cap+1e-12
        fc[mask,0]=np.minimum(fc[mask,0],cl);fc[mask,1]=np.maximum(fc[mask,1],cu)
        fc[mask,2]=np.minimum(fc[mask,2],dl);fc[mask,3]=np.maximum(fc[mask,3],du)
    # Every admissible predecessor command: maximum possible braking immediately,
    # zero drive. To avoid an unproved order through the load coupling use c in [0,1],
    # d in [0,2.5] only if requested; min displacement uses full brake/zero drive.
    # Monotonic total b in pressures, and net d-b nondecreasing in d, proved in text.
    pc=np.tile([1.,1.,0.,0.],(len(fc),1))
    F=enclosure(bf,xf,fc,h,method);L=enclosure(bp,xp,pc,h,method)
    M=0.
    for b,x in [(bf,xf),(bp,xp)]:
        V=x[3]+4*len(fc)*h
        M+=max(4.,min(b[0,1],9.81*b[4,1])+b[7,1]+b[8,1]*V*V+9.81*max(abs(b[9,0]),abs(b[9,1]))+max(abs(b[10,0]),abs(b[10,1])))
    remainder=M*h*h/8+1e-7
    closure=max(0,float(np.max(F[:,1]-L[:,0])))+remainder
    stopped=bool(F[-1,3]<1e-9)
    margin=gap-4-closure
    result=dict(status='CERTIFIED' if margin>=0 and stopped else 'UNKNOWN',reason='ok' if margin>=0 and stopped else ('insufficient_gap' if stopped else 'stop_bound_not_reached'),closure=closure,margin=margin,horizon=len(fc)*h,stopped=stopped,work_cells=len(fc)*(2**(depth_of(method)+1)-1)*2)
    if trace:result.update(t=np.arange(len(F))*h,follower=F,leader=L)
    return result

def box(index=0,broad=False):
    K=5.8+.15*np.sin(index);tf=.30+.02*(index%3);tr=.65+.025*(index%3)
    b=np.array([[K*.94,K*1.06],[.46,.54],[.43,.47],[.17,.195],[.48,.66],
                [tf*.80,tf*1.20],[tr*.80,tr*1.20],[.055,.08],[.00009,.00013],[-.005,.005],[-.025,.025]])
    if broad:b[0]=[5.,6.8];b[4]=[.40,.72];b[5]=[.20,.52];b[6]=[.42,.98]
    return b

def sample_parameters(rng,index=0,broad=False):
    b=box(index,broad);q=rng.uniform(b[:,0],b[:,1]);q[5:7]=b[5:7].mean(axis=1)
    q[4]=rng.uniform(b[4,0]+.015,b[4,1]-.015);q[10]=.015
    return q

def initial(v,zf=0.,zr=0.,ve=.03,ze=.015,drive=None,de=.08):
    return np.array([0.,0.,max(0,v-ve),v+ve,max(0,zf-ze),min(1,zf+ze),max(0,zr-ze),min(1,zr+ze),0. if drive is None else max(0.,drive-de),2.5 if drive is None else min(2.5,drive+de)])

def command(u,v=22.):
    return (min(1,max(0,-u/5.8)),min(2.0,max(0,u)+.068+.00011*v*v) if u>=0 else 0.)
