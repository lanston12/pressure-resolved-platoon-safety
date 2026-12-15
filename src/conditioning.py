"""Bounded asynchronous observation -> sound cover; truth never enters filter."""
from core import *
from plant_high_order import initial_state,schedule
import json,time,hashlib

@njit(cache=True)
def compatible_cells(intervals,b,nK=12,nS=8):
    kept=np.zeros((nK*nS,4));n=0
    for i in range(nK):
        for j in range(nS):
            bb=b.copy();bb[0]=b[0,0]+(b[0,1]-b[0,0])*np.array([i,i+1])/nK
            bb[1]=b[1,0]+(b[1,1]-b[1,0])*np.array([j,j+1])/nS;okay=True
            for row in intervals:
                vl,vu,zfl,zfu,zrl,zru,dl,du,al,au=row
                lo,hi=net_bounds(zfl,zfu,zrl,zru,dl,du,bb)
                lo-=bb[8,1]*vu*vu+9.81*bb[9,1]-bb[10,0]
                hi-=bb[8,0]*vl*vl+9.81*bb[9,0]-bb[10,1]
                if au<lo-1e-7 or al>hi+1e-7:okay=False;break
            if okay:kept[n]=np.array([*bb[0],*bb[1]]);n+=1
    return kept[:n]

def condition(intervals,b,epoch_valid=True):
    a=np.asarray(intervals,float)
    if not epoch_valid:return None,np.empty((0,4)),'epoch_invalid'
    if not valid_box(b) or a.ndim!=2 or a.shape[1]!=10 or len(a)==0 or not np.isfinite(a).all():
        return None,np.empty((0,4)),'invalid_observation'
    if np.any(a[:,::2]>a[:,1::2]) or np.any(a[:,0]<=0) or np.any(a[:,2:6]<0) or np.any(a[:,2:6]>1) or np.any(a[:,6]<0) or np.any(a[:,7]>2.5):
        return None,np.empty((0,4)),'invalid_observation'
    cells=compatible_cells(a,b)
    if not len(cells):return None,cells,'empty_consistency_set'
    new=b.copy();new[0]=[cells[:,0].min(),cells[:,1].max()];new[1]=[cells[:,2].min(),cells[:,3].max()]
    return new,cells,'ok'

def synchronize(values,stamps,jitter,drive_error,drive_rate=None,drive_residence=None):
    """values=(v,zf,zr,d,a), stamps in same order. Anchor is a's uncertain time.
    Continuous rate bounds are 10 m/s^2 and 5/2.5 pressure units/s. Drive
    either has a declared derivative bound or a whole command-residence hull.
    The latter is mandatory for discontinuous entered drive (R7 observations).
    """
    v,zf,zr,d,a=values;stamps=np.asarray(stamps);age=abs(stamps[:4]-stamps[4])+2*jitter
    ev=.015+10*age[0];ef=.012+5*age[1];er=.012+2.5*age[2]
    if drive_rate is not None:ed=drive_error+drive_rate*age[3];dl=max(0,d-ed);du=min(2.5,d+ed)
    elif drive_residence is not None:
        dl=max(0,min(d-drive_error,float(drive_residence[0])));du=min(2.5,max(d+drive_error,float(drive_residence[1])))
    else:raise ValueError('Drive needs a rate bound or complete residence window')
    return np.array([max(0,v-ev),v+ev,max(0,zf-ef),min(1,zf+ef),max(0,zr-er),min(1,zr+er),dl,du,a-.025,a+.025])

def information_box(i=0,broad=False):
    return box(i,broad)

def historical(q,seed,phase):
    rng=np.random.default_rng(seed);observations=[];intervals=[];traces=[]
    schedules=[np.array([[-1,.04,0],[.4,.28,0],[1.2,.48,0],[2.5,.08,.45],[3.3,.40,0],[4.3,.10,.30]]),
               np.array([[-1,.03,.2],[.4,.20,0],[1.2,.44,0],[2.3,.06,.5],[3.2,.36,0],[4.4,.10,.25]])]
    for ep,U in enumerate(schedules):
        z=rng.uniform(0,.12,2);x=initial_state(0.,rng.uniform(18,24),*z,q,phase,U[0,2]);y=schedule(q,x,U,.002,5.,phase)
        traces.append(y)
        for it in range(400,2401,100):
            row=y[it];vals=row[[2,3,4,10,13]]+rng.uniform(-1,1,5)*np.array([.015,.012,.012,.08,.025])
            stamps=row[0]+rng.uniform(-.002,.002,5)
            intervals.append(synchronize(vals,stamps,.002,.08,drive_rate=31.25))
            observations.append([ep,row[0],*vals,*stamps])
    return np.array(intervals),np.array(observations),np.array(traces)

def momentum_condition(traces,b,rng):
    # Only channels v, z_f, z_r, d_a and wheel peripheral speeds are sensed.
    # Wheel encoder triggered on integration endpoints. Other channels have
    # at most 2 ms displacement from the 2 ms acquisition grid.
    packets=[]
    for y in traces:
        obs=y[:,[2,3,4,10,5,6]].copy();obs[:,4:]*=.5
        obs+=rng.uniform(-1.,1.,obs.shape)*np.array([.015,.012,.012,.08,.05,.05])
        packets.append(obs)
    return condition_impulses(np.array(packets),b)

def condition_impulses(packets,b,epoch=True):
    if not epoch:return None,np.empty((0,4)),'epoch_invalid'
    if packets.shape!=(2,2501,6) or not np.isfinite(packets).all():return None,np.empty((0,4)),'invalid_observation'
    data=[]
    for obs in packets:
        for i,j in [(300,1200),(1500,2300)]:
            w=obs[i:j];err=np.array([.015,.012,.012,.08])+np.array([7.,4.,2.,31.25])*.004
            lo=np.maximum(0,w[:,:4]-err);hi=np.minimum([40.,1.,1.,2.5],w[:,:4]+err)
            # Wheel peripheral acceleration bounded by 400 m/s^2 on the declared domain.
            if np.any(lo>hi) or np.min(lo[:,0])<=0 or np.min(w[:,4:])<=.05+.002*400:continue
            delta=obs[j]-obs[i];L=delta[0]-.058;U=delta[0]+.058
            for a,il,iu in [(4,.024,.034),(5,.044,.062)]:
                l,u=mul(il,iu,delta[a]-.10,delta[a]+.10);L+=l;U+=u
            data.append((L,U,.002*lo.sum(axis=0),.002*hi.sum(axis=0),.002*(j-i),.002*sum(lo[:,0]**2),.002*sum(hi[:,0]**2)))
    if not data:return None,np.empty((0,4)),'invalid_observation'
    kept=[]
    for kl,ku in zip(np.linspace(*b[0],13)[:-1],np.linspace(*b[0],13)[1:]):
        for sl,su in zip(np.linspace(*b[1],9)[:-1],np.linspace(*b[1],9)[1:]):
            valid=True
            for L,U,lo,hi,T,vl,vu in data:
                lower=lo[3]-ku*max(s*hi[1]+(1-s)*hi[2] for s in (sl,su))-T*(b[7,1]+9.81*b[9,1]-b[10,0])-b[8,1]*vu
                upper=hi[3]-kl*min(s*lo[1]+(1-s)*lo[2] for s in (sl,su))-T*(b[7,0]+9.81*b[9,0]-b[10,1])-b[8,0]*vl
                if lower>U+1e-6 or upper<L-1e-6:valid=False;break
            if valid:kept.append([kl,ku,sl,su])
    a=np.array(kept)
    if not len(a):return None,np.empty((0,4)),'empty_consistency_set'
    c=b.copy();c[0]=[a[:,0].min(),a[:,1].max()];c[1]=[a[:,2].min(),a[:,3].max()]
    return c,a,'ok'

def fleet_calibration(seed,n=5):
    out=P/'formal_simulation/calibration';out.mkdir(parents=True,exist_ok=True);path=out/f'fleet_s{seed}_n{n}.npz'
    if path.exists():return path
    rng=np.random.default_rng(np.random.SeedSequence([seed,61]));qs=np.array([sample_parameters(rng,i) for i in range(n+1)]);phases=rng.uniform(0,6,n+1)
    ints=[];obs=[];trace=[];boxes=[];members=[];cells=[];reasons=[]
    for i,q in enumerate(qs):
        a,o,tr=historical(q,np.random.SeedSequence([seed,771,i]),phases[i]);b,k,r=momentum_condition(tr,information_box(i),np.random.default_rng(np.random.SeedSequence([seed,914,i])))
        boxes.append(b if b is not None else np.full((11,2),np.nan));ints.append(a);obs.append(o);trace.append(tr);reasons.append(r)
        cells.extend([[i,*z] for z in k]);members.append(any(z[0]<=q[0]<=z[1] and z[2]<=q[1]<=z[3] for z in k))
    np.savez_compressed(path,intervals=ints,observations=obs,calibration_traces=trace,information_boxes=boxes,surviving_cells=cells,
                        truth_member_OFFLINE=members,truth_parameters_OFFLINE=qs,phases_OFFLINE=phases,status=reasons)
    return path

def load_fleet_information(seed,n):
    path=P/'formal_simulation/calibration'/f'fleet_s{seed}_n{n}.npz'
    with np.load(path) as d:b=d['information_boxes'].copy()
    return b,hashlib.sha256(path.read_bytes()).hexdigest()
