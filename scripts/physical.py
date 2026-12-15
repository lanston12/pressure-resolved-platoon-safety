"""Independent pressure, reversal, low-speed and out-of-domain pairs."""
from pathlib import Path
import sys,json,csv,argparse
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from core import *
from conditioning import historical,momentum_condition
from plant_high_order import initial_state,schedule,constants
from momentum import TAIL,SLIP,BETA,RHO
def run(out,n=24):
    out.mkdir(parents=True,exist_ok=False);rows=[]
    for k in range(n):
        seed=920001+k;rng=np.random.default_rng(seed)
        kind='nominal' if k<8 else ('reversal' if k<14 else ('low_speed' if k<20 else 'outside'))
        q=sample_parameters(rng,1);p=sample_parameters(rng,0);ph,pp=rng.uniform(0,6,2);gap=[24.,32.,40.,44.][k%4]
        v=rng.uniform(14,23) if kind!='low_speed' else [.2,1.,3.,5.,.5,8.][k-14]
        vp=max(0.,v+rng.uniform(-1.3,1.3));z=rng.uniform(.01,.35,2);zp=rng.uniform(0,.25,2)
        if kind in ['low_speed','reversal']:z=np.array([.85,.06]) if k%2 else np.array([.05,.88])
        r=[.4,.8,1.2][k%3]
        a=[[-1.,.10,.4],[.05,.05,1.4]]
        if kind=='reversal':
            r=1.2;a+=[[.28,.88,0.],[.63,0.,1.65],[.89,.52,0.]]
        a.append([CLOCK.issue(r),1.,0.]);U=np.array(a);U[1:,0]+=rng.choice([.01,.02,.03],len(a)-1)
        y0=initial(v,*z,drive=.4);w0=initial(vp,*zp,drive=0.)
        b,c=box(1),box(0);hist=[]
        for j,(par,phi,bx) in enumerate([(q,ph,b),(p,pp,c)]):
            _,_,tr=historical(par,921001+k*2+j,phi);h,cells,why=momentum_condition(tr,bx,np.random.default_rng(922001+k*2+j))
            assert why=='ok';hist.append((h,cells))
        fault='none'
        if kind=='outside':
            if k%2:q[0]*=.70;fault='hidden_K_loss'
            else:q[4]=.24;fault='hidden_adhesion_loss'
        x=initial_state(0.,v,*z,q,ph,.4);w=initial_state(0.,vp,*zp,p,pp,0.)
        yp=np.array([[-1.,1.,0.]])
        y=schedule(q,x,U,.002,16.,ph);l=schedule(p,w,yp,.002,16.,pp)
        close=y[:,1]-l[:,1];peak=close.max();idx=int(close.argmax())
        data=dict(follower=y,leader=l,pf=q,pp=p,phases=[ph,pp],commands=U,dispatch=np.array(a),cells_f=hist[0][1],cells_p=hist[1][1])
        for label,bf,bp,method in [('split_prior',b,c,'split1'),('net_prior',b,c,'net0'),('net_conditioned',hist[0][0],hist[1][0],'net0')]:
            cert=certify(bf,bp,y0,w0,a,r,gap-.24,method,rolling=True,trace=True)
            tubes=cert['tubes'];tube=tubes[0]
            # Audit every sample against the parent and each truth-containing child.
            worst=np.zeros(8)
            for j,tb in enumerate(tubes):
                if j:
                    lf,lp=[(0.,0.),(.5,.5),(0.,.5),(.5,0.)][j-1]
                    if not (.46+.08*lf-1e-10<=q[1]<=.50+.08*lf+1e-10 and .46+.08*lp-1e-10<=p[1]<=.50+.08*lp+1e-10):continue
                loc=np.rint(tb[:,0]/.002).astype(int);yf=y[loc];yl=l[loc];m,R,Jf,Jr,ks,*_=constants(ph)
                moment=yf[:,2]+(Jf*yf[:,5]+Jr*yf[:,6])/(m*R)
                errs=[max(yf[:,1]-tb[:,1]),max(tb[:,2]-yl[:,1]),max(moment-tb[:,3]),max(tb[:,5]-yl[:,2]),
                      max(np.max(tb[:,6]-yf[:,3]),np.max(yf[:,3]-tb[:,7])),max(np.max(tb[:,8]-yf[:,4]),np.max(yf[:,4]-tb[:,9])),
                      max(np.max(tb[:,10]-yf[:,10]),np.max(yf[:,10]-tb[:,11])),y[-1,1]-yf[-1,1]-TAIL]
                worst=np.maximum(worst,errs)
            data[label]=tube
            tstop=np.where(y[:,2]>.001)[0]
            row=dict(seed=seed,kind=kind,fault=fault,method=label,gap=gap,v=v,vp=vp,peak=float(peak),peak_time=.002*idx,terminal=close[-1],upper=cert['closure'],excess=cert['closure']-peak,
                     status=cert['status'],domain=kind!='outside',admitted_in_domain=kind!='outside' and cert['status']=='CERTIFIED',observed_false_gap=cert['status']=='CERTIFIED' and gap-peak<4,
                     horizon=cert['horizon'],low_speed_bound_s=cert['low_speed_deadline'],last_moving_s=.002*int(tstop[-1]) if len(tstop) else 0.,cells=cert['work_cells'],min_gap=gap-peak,
                     max_endpoint_excess=worst.max(),peak_excess=max(0.,peak-cert['closure']),K_width=bf[0,1]-bf[0,0],s_width=bf[1,1]-bf[1,0])
            row.update(dict(zip(['follower_position','leader_position','momentum','leader_speed','front_pressure','rear_pressure','drive','storage_tail'],worst)))
            rows.append(row)
        np.savez_compressed(out/f'pair_{k:02}.npz',**data)
        print(k,kind,round(peak,4),round(rows[-1]['upper'],4),rows[-1]['max_endpoint_excess'],flush=True)
    with (out/'physical.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--destination',type=Path,required=True);arg.add_argument('--sample',action='store_true');a=arg.parse_args()
    run(a.destination,1 if a.sample else 24)
