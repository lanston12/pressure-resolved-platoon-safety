"""One-sided proof for the ten-state plant. No hidden tire or wheel samples.
The scalar momentum budget is valid with unilateral wheel locks. A shifted
storage bound pays for all remaining travel, even if low-speed motion restarts.
"""
import numpy as np
from numba import njit
from contract import CLOCK
GLO=9.81*np.sqrt(1-.005**2)
NLO,NHI=2.94,5.96
IF,IR=.034,.062
IU=IF+IR
SLIP=4.5
VC=3.2
FLOOR=(1+IU)*VC+IU*SLIP
RHO=1.30
CMIN=.48*2.94
EPS=RHO*RHO/(4*CMIN)
BETA=2*(RHO-EPS)+.055-9.81*.005-.025
CAP=.66*(9.81-NLO)
TAIL=(.5*FLOOR**2+.5*IU*SLIP**2+(CAP+RHO)**2/(1.2e6/16960.))/BETA
@njit(cache=True)
def flow(z,c,b,j,h,upper):
    tau=b[j,0] if ((c>=z)==upper) else b[j,1]
    return c+(z-c)*np.exp(-h/tau)
@njit(cache=True)
def loss(b,zf,zr,d,net):
    # Loss is minus the tire/drive part of the derivative of total momentum.
    k=b[0,0];s0,s1=b[1];cf=2*(18000./16960.)*VC
    if net:
        best=1e6
        for n in (NLO,NHI):
            f=min(.48*n,cf-.66*n)
            r=min(.48*(GLO-n),cf-.66*(9.81-n))
            for s in (s0,s1):
                best=min(best,min(k*s*zf-.5*d,f)+min(k*(1-s)*zr-.5*d,r))
        return best
    return min(k*s0*zf-.5*d,.48*NLO,cf-.66*NHI)+min(k*(1-s1)*zr-.5*d,.48*(GLO-NHI),cf-.66*(9.81-NLO))
@njit(cache=True)
def propagate(b,p,xf,xp,cmd,h,net,rolling,trace):
    # t, follower upper distance, predecessor lower distance, upper/lower
    # momentum, speed lower, pressure lower/upper, drive lower/upper, cell rate.
    n=len(cmd)
    out=np.zeros((n+1 if trace else 1,13))
    zf,zu,zr,zv,dl,du=xf[4:]
    af,ar=xp[5],xp[7]
    P0=xf[3]*(1+IU)+(0. if rolling else IU*SLIP)
    top=max(FLOOR,P0);bot=xp[2]*(1.068 if rolling else 1.)
    pred=max(0.,(bot-IU*SLIP)/(1.+IU))
    sf=0.;sp=0.;cl=0.;vmax=top
    out[0]=np.array([0.,sf,sp,top,bot,pred,zf,zu,zr,zv,dl,du,0.])
    for j in range(n):
        c,C,d,D=cmd[j]
        c=max(0.,c-.003);C=min(1.,C+.003)
        f0=flow(zf,c,b,5,h,False);f1=flow(zu,C,b,5,h,True)
        r0=flow(zr,c,b,6,h,False);r1=flow(zv,C,b,6,h,True)
        d0=d+(dl-d)*np.exp(-h/(.16 if d>=dl else .08))
        d1=D+(du-D)*np.exp(-h/(.08 if D>=du else .16))
        a=-loss(b,min(zf,f0),min(zr,r0),max(du,d1),net)-b[7,0]-9.81*b[9,0]+b[10,1]
        pu=max(FLOOR,top+h*a)
        # A convex floor on the affine comparison gives a trapezoidal upper integral.
        sf+=.5*h*(top+pu)
        af=flow(af,1.,p,5,h,True);ar=flow(ar,1.,p,6,h,True)
        k=p[0,1]
        if net:
            torque=max(max(k*p[1,0]*af,7.*IF)+max(k*(1-p[1,0])*ar,7.*IR),
                       max(k*p[1,1]*af,7.*IF)+max(k*(1-p[1,1])*ar,7.*IR))
        else:torque=max(k*p[1,1]*af,7.*IF)+max(k*(1-p[1,0])*ar,7.*IR)
        bot=max(0.,bot-h*(torque+p[7,1]+p[8,1]*bot**2+9.81*p[9,1]-p[10,0]))
        pred=max(0.,(bot-IU*SLIP)/(1.+IU))
        cl=max(cl,sf-sp)
        sp+=h*pred
        zf,zu,zr,zv,dl,du=f0,f1,r0,r1,d0,d1
        top=pu;vmax=max(vmax,top)
        if trace:out[j+1]=np.array([(j+1)*h,sf,sp,top,bot,pred,zf,zu,zr,zv,dl,du,a])
        if top<=FLOOR+1e-12 and min(zf,zr)>=.8 and du<=.1 and c>=.997-1e-10 and D==0.:
            # Require the entire remaining command hull to be full brake.
            final=True
            for l in range(j+1,n):
                if cmd[l,0]<1. or cmd[l,3]>0.:final=False;break
            if final:return max(cl,sf+TAIL-sp),j+1,vmax,out,sf,sp
    return np.inf,n,vmax,out,sf,sp

def horizon(b,x,r):
    # Minimum aggregate momentum loss after z>=0.8, drive<=0.1 exceeds 3 m/s^2.
    t=r+max(max(b[5,1],b[6,1])*np.log(.997/.197),.16*np.log(25.))
    return t+(max(FLOOR,x[3]*(1+IU)+IU*SLIP)+2.52*t)/3.+.16

def valid_domain(b):
    return (b.shape==(11,2) and np.all(np.isfinite(b)) and np.all(b[:,0]<=b[:,1]) and
        b[0,0]>=5.30 and b[0,1]<=6.32 and b[1,0]>=.46 and b[1,1]<=.54 and
        b[2,0]>=.43 and b[2,1]<=.47 and b[3,0]>=.17 and b[3,1]<=.195 and
        b[4,0]>=.48 and b[4,1]<=.66 and b[5,0]>0 and b[6,0]>0 and
        b[5,1]>=.25 and b[6,1]>=.5 and b[7,0]>=.055 and b[7,1]<=.08 and
        b[8,0]>=0 and b[8,1]<=.00013 and np.max(abs(b[9]))<=.005 and np.max(abs(b[10]))<=.025)

def certify_dynamic(bf,bp,xf,xp,commands,prefix_end,gap=1e9,method='net0',h=.04,prelude=None,trace=False,rolling=False):
    from core import command_kernel
    def unknown(reason):return dict(status='UNKNOWN',reason=reason,closure=np.inf,margin=-np.inf,work_cells=0)
    try:
        a=np.asarray(commands,float)
        if not CLOCK.validate(a,prefix_end,prelude):return unknown('invalid_history_or_braking_suffix')
    except (ValueError,TypeError,IndexError):return unknown('malformed_history')
    if not (valid_domain(bf) and valid_domain(bp)):return unknown('parameter_domain')
    if not (np.isfinite(gap) and .001<=h<=.1 and prefix_end<=1.2 and method in ('net0','split1')):return unknown('unsupported_query')
    for x in (xf,xp):
        if x.shape!=(10,) or not np.isfinite(x).all() or np.any(x[::2]>x[1::2]) or np.any(x[:2]!=0) or x[2]<0 or x[3]>30 or np.any(x[4:]<0) or np.any(x[4:8]>1) or x[9]>2.5:return unknown('invalid_information')
    H=horizon(bf,xf,prefix_end)
    cmd=command_kernel(H,h,a,np.array([CLOCK.physical_min,CLOCK.latest]))
    if prelude is not None:
        end=int(np.floor((prelude[0]+1e-10)/h))+1
        for l in (0,2):
            cmd[:end,l]=np.minimum(cmd[:end,l],prelude[l+1]);cmd[:end,l+1]=np.maximum(cmd[:end,l+1],prelude[l+2])
    net=method=='net0';fractions=[(0.,1.)] if net else [(0.,1.),(0.,.5),(.5,1.)]
    groups=[]
    for left,right in fractions:
        b=bf.copy();p=bp.copy()
        for box in (b,p):
            s0,s1=box[1];box[1]=[s0+(s1-s0)*left,s0+(s1-s0)*right]
        # Follower upper and predecessor lower are separable. Independent static
        # splits are combined only after taking each side's extremum.
        groups.append(propagate(b,p,xf,xp,cmd,h,net,rolling,trace))
    if any(not np.isfinite(g[0]) or g[2]>=40 for g in groups):return unknown('domain_or_terminal_failure')
    closure=groups[0][0]+1e-6
    # A Cartesian static cover is necessary. Include the two cross-pairings.
    if not net:
        for lf,lp in [(0.,.5),(.5,0.)]:
            b=bf.copy();p=bp.copy()
            for box,left in [(b,lf),(p,lp)]:
                s0,s1=box[1];box[1]=[s0+(s1-s0)*left,s0+(s1-s0)*(left+.5)]
            groups.append(propagate(b,p,xf,xp,cmd,h,False,rolling,trace))
        if any(not np.isfinite(g[0]) or g[2]>=40 for g in groups):return unknown('unresolved_child')
        closure=min(closure,max(z[0] for z in groups[1:])+1e-6)
    margin=gap-4.-closure
    z=dict(closure=closure,margin=margin,status='CERTIFIED' if margin>=0 else 'UNKNOWN',
           reason='ok' if margin>=0 else 'insufficient_gap',horizon=max(g[1] for g in groups)*h,
           work_cells=2*sum(g[1] for g in groups),travel_tail=TAIL,low_speed_deadline=max(g[1] for g in groups)*h+TAIL/.1)
    if trace:z['tubes']=[g[3][:g[1]+1].copy() for g in groups]
    return z
