"""Recompute per-run and paired summaries from a fresh fleet output directory."""
from pathlib import Path
import sys,json,collections,csv,numpy as np,argparse
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from core import *
from plant_high_order import constants,diagnostics
from momentum import *
from closed_loop import leader_command
from numba import njit
def save(f,rows):
 with f.open('w',newline='') as h:
    w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def loadj(f):return [json.loads(z) for z in f.read_text().splitlines()]
@njit(cache=True)
def audit(y,q,ph,hidden):
    e=0.;vf=0.;nu=0.;gap=1e5;wmax=-1e10;br=0.;amax=0.;minload=100.;maxload=0.;ac=0.
    for k in range(len(y)):
        ti=k*.005
        if ti>=4.5:q[:,4]=np.maximum(.49,q[:,4]-.0003*.005)
        if hidden and ti>=5:q[1,4]=.24
        for i in range(6):
            x=y[k,i];p=q[i];b=np.empty((11,2));b[:,0]=p;b[:,1]=p
            ref=net_bounds(x[2],x[2],x[3],x[3],x[9],x[9],b)[0]-p[8]*x[1]**2-9.81*p[9]
            dl=ref-1.375;du=ref+.775
            if x[1]<=0:dl=max(0.,dl);du=max(0.,du)
            D=diagnostics(ti,x,np.zeros(2),p,ph[i])
            e=max(e,dl-D[0],D[0]-du);nu=max(nu,abs(D[1]))
            wmax=max(wmax,max(D[6],D[7]));vf=max(vf,x[1]);minload=min(minload,x[8]);maxload=max(maxload,x[8])
            mm,R,jf,jr,st,pt,td=constants(ph[i])
            for jj in range(2):br=max(br,abs(st*x[6+jj])-p[4]*D[4+jj])
            if i>0:gap=min(gap,y[k,i-1,0]-x[0]-12)
    return e,nu,wmax,vf,minload,maxload,br,gap
@njit(cache=True)
def history_error(states,u,step,end,i,hist,pre):
    mismatch=0.
    for k in range(step,end):
        time=(k-step)*.005
        c=u[k,i,0];d=u[k,i,1]
        if time<=pre[0]+1e-9:
            mismatch=max(mismatch,pre[1]-c,c-pre[2],pre[3]-d,d-pre[4]);continue
        best=1e3
        for j in range(len(hist)):
            start=-1e6 if j==0 else hist[j,0]+.01
            stop=1e6 if j==len(hist)-1 else hist[j+1,0]+.035
            if start<=time+1e-9 and stop>=time-1e-9:
                best=min(best,max(abs(hist[j,1]-c),abs(hist[j,2]-d)))
        mismatch=max(mismatch,best)
    return mismatch
def study_run(d,r):
    g=r['job']['group'];base=d/g/'c3'/r['tag']
    def f(s):return Path(str(base)+s)
    meta=json.loads(f('.json').read_text());z=np.load(f('.npz'));y=z['states'];pars=z['truth_parameters'];ph=z['phases'];boxes=z['information_boxes']
    res,aa,sl,vmax,nl,nh,br,mingap=audit(y,pars.copy(),ph,meta['fault']=='adhesion')
    ev=loadj(f('.events.jsonl'));certs=loadj(f('.certificates.jsonl'));tim=loadj(f('.timing.jsonl'))
    u=np.zeros((len(y),6,2));u[:,:,0]=1.
    last=[0]*6;entry={};margins=[];holds=0;prev=np.tile([1.,0.],(6,1));lastchange=np.zeros(6)
    for v in ev:
        if v['event'] in ['BRAKE','ENTRY']:
            i=v['vehicle'];k=round(v['t']/.005);u[last[i]:k,i]=prev[i];val=np.array([v['c'],v['d']])
            if np.max(abs(prev[i]-val))>1e-8:
                holds+=int(v['t']-lastchange[i]<.02-1e-9);lastchange[i]=v['t']
            last[i]=k;prev[i]=val
            if v['event']=='BRAKE':entry[i,v['token']]=v['t']
    for i in range(1,6):u[last[i]:,i]=prev[i]
    expiry={(v['vehicle'],v['token']) for v in ev if v['event']=='EXPIRY'}
    truthinfo=ce=hh=0.;badclock=0;until=[len(y)-1]*6;expt=collections.Counter();sel=collections.Counter()
    for w in reversed(certs):
        i=w['j']+1;k=round(w['origin']/.005);lastk=until[i];until[i]=round(w['install']/.005)
        a=np.array(w['commands']);pre=np.array(w['prelude']);latest=w['expiry']-w['origin'];key=(i,w['token'])
        badclock+=int(abs(a[-1,0]+.035-latest)>1e-8 or w['install']>w['origin']+.08+1e-8 or w['margin']<0)
        if key in expiry and key in entry:margins.append(w['expiry']-entry[key])
        sel[round(latest+.002,2)]+=1;expt[w['alpha']]+=1
        hh=max(hh,history_error(y,u,k,lastk,i,a,pre))
        for j,init in [(i,w['xf']),(i-1,w['xp'])]:
            x=y[k,j];actual=np.array([0,x[1],x[2],x[3],x[9]])
            truthinfo=max(truthinfo,max(init[::2]-actual),max(actual-init[1::2]))
        peak=np.max(y[k:lastk+1,i,0]-y[k,i,0]-y[k:lastk+1,i-1,0]+y[k,i-1,0])
        ce=max(ce,peak-w['closure'])
    trig=collections.Counter(v.get('reason','') for v in ev if v['event']=='UNKNOWN')
    tr=np.array([a['total_ms']+a['enqueue_ms'] for a in tim])
    assert abs(mingap-meta['min_gap'])<1e-7
    row={k:v for k,v in meta.items() if k not in ['rejected','calibration_sha256','certified_violation']}
    row.update(group=g,events=len(ev),installed=len(certs),min_margin_ms=min(margins)*1000 if margins else '',relevant_entries=len(margins),expirations=len(expiry),censored=len(certs)-len(expiry),clock_mismatches=badclock,hold_violations=holds,history_excess=hh,info_excess=truthinfo,active_closure_excess=ce,max_speed=vmax,min_nf=nl,max_nf=nh,max_positive_slip=sl,max_abs_acceleration=aa,bristle_cap_excess_N=br,legacy_excess=res,prior_violation=meta['fault']=='adhesion',p50_ms=np.quantile(tr,.5),p95_ms=np.quantile(tr,.95),max_ms=tr.max(),query_cap_hits=sum(v['certificate_calls']==16 for v in tim),max_work=max(v['work_cells'] for v in tim),late=meta['rejected'].get('late_completion',0),order=meta['rejected'].get('out_of_order',0),no_plan=meta['rejected'].get('certificate_unknown',0),hold_rejections=meta['rejected'].get('entry_or_hold_window',0),expired_epoch=trig['epoch_invalid'],entry_timeout=trig['entry_timeout'],pressure_conflict=trig['pressure_sensor_inconsistent'],intervention_full=expt[1.],intervention_half=expt[.5],selected_02=sel[.2],selected_04=sel[.4],selected_08=sel[.8],selected_12=sel[1.2])
    return row
def effects(rows,methods):
    seeds=sorted({r['seed'] for r in rows});out=[]
    for m in methods[:3]:
        for metric in ['moving_brake_s','normal_moving_duty','speed_rmse','gap_rmse','command_switches','command_TV','total_p99_ms','brake_demand_s','acceptance_rate','min_gap','no_plan','intervention_full','intervention_half','buffer_steps']:
            dif=[]
            for s in seeds:
                def value(a):return np.mean([r[metric] for r in rows if r['method']==a and r['seed']==s])
                dif.append(value(methods[3])-value(m))
            mean=float(np.mean(dif));h=float(t.ppf(.975,len(seeds)-1)*np.std(dif,ddof=1)/np.sqrt(len(seeds)))
            out.append(dict(A=methods[3],B=m,metric=metric,n=len(seeds),mean=mean,halfwidth95=h,lower=mean-h,upper=mean+h))
    return out
def main(d):
    status=json.loads((d/'run_status.json').read_text());a=[]
    for j,r in enumerate(status):
        if r['status']!='completed':continue
        a.append(study_run(d,r))
        if j%10==0:print(j,'audited',flush=True)
    save(d/'runs.csv',a)
    methods=json.loads((ROOT/'configs/protocol.json').read_text())['methods']
    main=[r for r in a if r['group']=='common']
    if len(main)==80:
        for i in sorted({r['seed'] for r in main}):
            assert len({r['tape_sha256'] for r in main if r['seed']==i})==1
        save(d/'paired.csv',effects(main,methods))
    s=[]
    for g in ['common','original','extension','critical','fault']:
        for m in methods:
            z=[r for r in a if r['group']==g and r['method']==m]
            if not z:continue
            q=dict(group=g,method=m,n=len(z),initial=sum(r['initial_certified'] for r in z),legacy_exceeded=sum(r['legacy_excess']>1e-7 for r in z),min_gap=min(r['min_gap'] for r in z))
            for key in ['moving_brake_s','normal_moving_duty','command_switches','speed_rmse','gap_rmse','total_p99_ms','brake_demand_s','acceptance_rate','buffer_steps','no_plan','intervention_full','intervention_half','selected_02','selected_04','selected_08','selected_12']:
                q[key]=np.mean([r[key] for r in z])
            s.append(q)
    save(d/'summary.csv',s)
    print(json.dumps(s[:4],indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
