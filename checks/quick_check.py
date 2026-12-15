from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from core import *
from momentum import BETA,TAIL,FLOOR,EPS,RHO,loss
from conditioning import condition_impulses,information_box,historical,momentum_condition
from plant_high_order import initial_state,schedule
def screen():
    from closed_loop import METHODS
    data=[]
    for v in [22.,20.,18.,16.,14.,12.]:
        for method in ['split1','net0']:
            vals=[]
            for i in range(1,6):
                xf=np.array([0.,0.,v-.28,v+.28,0.,.095,0.,.095,0.,.08])
                z=certify(box(i),box(i-1),xf,xf,[[-1,1,0]],0,39.76,method,rolling=True)
                vals.append(z['closure'])
            data.append(dict(nominal_speed=v,mode=method,worst_closure=max(vals),guaranteed_gap_required=max(vals)+4.24))
    speed=next(v for v in [22.,20.,18.,16.,14.,12.] if all(x['guaranteed_gap_required']<=40 for x in data if x['nominal_speed']==v))
    return speed,data
def run():
    b=box();x=initial(18.,.1,.1,drive=0.);r=.4
    assert CLOCK.issue(r)==.363 or abs(CLOCK.issue(r)-.363)<1e-12
    for issue,ok in [(.368,False),(.363,True),(.363001,False)]:
        for fun in [certify,certify_aggregate]:
            z=fun(b,b,x,x,[(-1.,0.,0.),(issue,1.,0.)],r,300.,'net0')
            assert (z['status']=='CERTIFIED')==ok,z
    assert CLOCK.replace(0.,.2,.080,0.,.10,CLOCK.issue(.2)) is not None
    assert CLOCK.replace(0.,.2,.081,0.,.10,CLOCK.issue(.2)) is None
    assert CLOCK.replace(0.,.2,.08,0.,.14,CLOCK.issue(.2)) is None
    assert not CLOCK.validate(np.array([[-1.,0.,0.],[.15,0.,1.],[.163,1.,0.]]),.2)
    assert not CLOCK.validate(np.array([[-1.,0.,0.],[0.,0.,1.],[.163,1.,0.]]),.2,[.16,0.,1.,0.,1.])
    assert CLOCK.expiry(2.,.4)<2.4 and CLOCK.expiry(2.,.4)<2.5
    assert np.allclose(make_commands(.5,.04,[[-1.,.1,1.],[.1,1.,0.]],(.01,.035))[2],[.1,1.,0.,1.])
    assert certify(b,b,x,x,[(-1.,1.,0.)],0.,4.)['status']=='UNKNOWN'
    bad=b.copy();bad[4,0]=.24
    assert certify(bad,b,x,x,[(-1.,1.,0.)],0.,100.)['reason']=='parameter_domain'
    assert BETA>0 and .8*5.3*.46-.05>RHO+EPS
    assert all(loss(box(i),.8,.8,.1,a)-.02>3. for i in range(6) for a in (True,False))
    assert condition_impulses(np.zeros((2,2501,6)),b,False)[2]=='epoch_invalid'
    speed,rows=screen()
    print(json.dumps(dict(common_speed=speed,screen=rows,tail_m=TAIL,beta=BETA,floor=FLOOR),indent=1),flush=True)
    rng=np.random.default_rng(910001);q=sample_parameters(rng);phase=.6
    _,_,history=historical(q,910002,phase);hull,cells,reason=momentum_condition(history,b,rng)
    assert reason=='ok' and any(a<=q[0]<=c and l<=q[1]<=u for a,c,l,u in cells)
    y=schedule(q,initial_state(0.,speed,.02,.04,q,phase),np.array([[-1.,1.,0.]]),.005,10.,phase)
    assert y[-1,2]<.1
    print('PASS: clock, pending, hold, late suffix, UNKNOWN, pressure history, membership and independent braking',flush=True)
if __name__=='__main__':run()
