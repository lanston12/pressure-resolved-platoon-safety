"""Causal multi-vehicle simulation with an independent actuator event clock.
Condensed performance controller and independent momentum certificate.
"""
from core import *
from plant_high_order import physical_rhs,truth_step,initial_state,diagnostics,constants
from conditioning import load_fleet_information,condition,information_box
import json,time,heapq,hashlib
from performance import Performance
METHODS={'split_cal_deadline':('split1','deadline'),'net_cal_deadline':('net0','deadline'),
         'net_cal_tail':('net0','tail'),'net_cal_fixed':('net0','fixed')}

def leader_command(t,scene):
    if scene in ('E','Eb'):
        if 6<=t<11.5:return (1.,0.)
        if t>=11.5:return (0.,1.45 if t<20 else .5)
        return command(.35*np.sin(1.5*t))
    if 5<=t<5.6:return command(1.2)
    if 5.6<=t<6.6:return command(-3.2)
    if 6.6<=t<8:return command(1.4)
    if 15<=t<19.5:return (1.,0.)
    if t>=19.5:return (0.,1.5)
    return command(.3*np.sin(.8*t))

def plan(bf,bp,xf,xp,gap,old_commands,nominal,kind,method,fixed=.4):
    tic=time.perf_counter();work=0;calls=0;best=None
    old=np.asarray(old_commands,float);prelude=(CLOCK.takeover,float(min(0,old[:,0].min())),1.,0.,float(max(old[:,1].max(),2.)))
    # Tighten the takeover union to the actual old and proposed commands for each candidate.
    for alpha in (0.,.5,1.):
        seq=np.asarray(nominal,float)*(1-alpha)+alpha*np.array([1.,0.])
        families=['held','predictive'] if kind=='tail' else ['held']
        answers=[]
        for family in families:
            horizons=[fixed] if kind=='fixed' else [1.2,.8,.4,.2]
            for r in horizons:
                commands=[(-1.,*old[0]),(0.,*seq[0])]
                if family=='predictive':
                    for j in range(1,min(len(seq),int(round(r/.1))-1)):
                        commands.append(((j+1)*.1-.03,*seq[j]))
                commands.append((CLOCK.issue(r),1.,0.))
                pc=(CLOCK.takeover,float(min(old[:,0].min(),seq[0,0])),float(max(old[:,0].max(),seq[0,0])),
                    float(min(old[:,1].min(),seq[0,1])),float(max(old[:,1].max(),seq[0,1])))
                H=dynamic_horizon(bf,xf,r)
                needed=0 if H is None else 2*int(np.ceil(H/.04))*(5 if method=="split1" else 1)
                if calls>=16 or work+needed>30000:break
                cert=certify(bf,bp,xf,xp,commands,r,gap,method,h=.04,prelude=pc)
                calls+=1;work+=cert.get('work_cells',0)
                if work>30000:break
                if cert['status']=='CERTIFIED':
                    answers.append(dict(r=r,commands=commands,first=seq[0].tolist(),family=family,alpha=alpha,
                                        margin=cert['margin'],closure=cert['closure'],prelude=pc))
                    break
                if calls>=16:break
            if calls>=16 or work>30000:break
        if answers:
            best=max(answers,key=lambda z:(z['r'],z['family']=='predictive'));break
        if calls>=16 or work>30000:break
    return best,dict(certificate_ms=1000*(time.perf_counter()-tic),certificate_calls=calls,work_cells=work)

@njit(cache=True)
def fleet_step(t,x,cmd,pars,phases,h):
    y=np.empty_like(x)
    for i in range(len(x)):y[i]=truth_step(t,x[i],cmd[i],pars[i],phases[i],h)
    return y

def simulate(seed,scene,method,n=5,duration=24.,dt=.005,group='trials',fault=None,measured=False,fixed=.4,initial_gap=None,speed=22.):
    out=P/group/'c3';out.mkdir(parents=True,exist_ok=True)
    tag=f'{scene}_{method}_s{seed}_n{n}_T{duration}_f{fixed}_g{initial_gap}_{fault or "nominal"}_{"measured" if measured else "tape"}_{dt}'
    dest=out/(tag+'.json')
    if dest.exists():return json.loads(dest.read_text())
    rng=np.random.default_rng(np.random.SeedSequence([seed,60]));T=int(round(duration/.1));N=int(round(duration/dt))
    physical=np.random.default_rng(np.random.SeedSequence([seed,61]));q=np.array([sample_parameters(physical,i) for i in range(n+1)])
    q_initial=q.copy();phases=physical.uniform(0,6,n+1);boxes=[information_box(i) for i in range(n+1)]
    historical_boxes,calibration_sha=load_fleet_information(seed,n)
    if '_cal_' in method:boxes=list(historical_boxes)
    calibration_ok=all(valid_box(b) for b in boxes)
    if fault=='calibration_inconsistent' and '_cal_' in method:
        archive=np.load(P/'formal_simulation/calibration'/f'fleet_s{seed}_n{n}.npz')
        corrupted=archive['observations'][1].copy();corrupted[0,6]+=8
        calibration_ok=condition(corrupted,box(1))[0] is not None
    if not calibration_ok:boxes=[information_box(i) for i in range(n+1)]
    noise=rng.uniform(-1,1,(T,n,6));loss=rng.random((T,n));delays=rng.choice([.015,.035,.065,.14,.32],(T,n),p=[.3,.3,.2,.12,.08])
    entry=rng.choice([.01,.02,.03],(T,n));tape_digest=hashlib.sha256(noise.tobytes()+loss.tobytes()+delays.tobytes()+entry.tobytes()).hexdigest()
    if fault=='pending_commands':
        delays[::3]=.08;entry[:]=.03
        tape_digest=hashlib.sha256(noise.tobytes()+loss.tobytes()+delays.tobytes()+entry.tobytes()).hexdigest()
    mode,executor=METHODS[method]
    x=np.zeros((n+1,10));gap0=40. if scene in ('E','Eb') else 44.
    if fault=='initial_gap':gap0=5.
    if initial_gap is not None:gap0=float(initial_gap)
    x[:,0]=-np.arange(n+1)*(12+gap0);x[:,1]=speed+physical.uniform(-.25,.25,n+1)
    x[:,2:4]=physical.uniform(0,.08,(n+1,2));cmd=np.tile([1.,0.],(n+1,1));cmd[0]=leader_command(0,scene)
    x=np.array([initial_state(x[i,0],x[i,1],x[i,2],x[i,3],q[i],phases[i]) for i in range(n+1)])
    ctrs=[Performance(i) for i in range(1,n+1)]
    packet=[dict(t=0.,x=x[j].copy()) for j in range(n)]
    rev=np.zeros(n,dtype=int);generation=np.full(n,-1,dtype=int);expiry=np.full(n,1e9);last_entry=np.zeros(n)
    active=[None]*n;pending=[[] for _ in range(n)];valid=np.ones(n,dtype=bool);init_cert=[]
    entry_fault=np.zeros(n,dtype=bool)
    events=[];certs=[];timings=[];queue=[];counter=0;wire=0;rejected={};accepted=0;proposals=0;buffer_steps=0;expiry_bad=0;premise=0
    switches=0;tv=0.;movingbrake=0.;movingtime=0.;demand=0.;normal=0.;holdtime=0.;tailtime=0.;violduration=0.;mingap=1e9;lastgen_applied=np.full(n,-1)
    residual_excess=0.;friction_excess=0.;load_error=0.;
    states=np.empty((N+1,n+1,10));samples=[];commands_log=[];exp_log=[];acc_log=[];origins=np.zeros(n);a_last=np.zeros(n+1);jerk2=0.;begin=time.perf_counter()
    def log(t,typ,j,**kw):events.append(dict(t=round(t,9),event=typ,vehicle=j+1,**kw))
    def push(t,prio,typ,data):
        nonlocal counter
        counter+=1;clock_time=np.ceil((float(t)-1e-10)/dt)*dt
        heapq.heappush(queue,(round(float(clock_time),9),prio,counter,typ,data))
    def reject(t,j,reason,gen):
        rejected[reason]=rejected.get(reason,0)+1;log(t,'REJECT',j,reason=reason,generation=int(gen))
    def entry_fault_brake(at,j,gen):
        # An overdue irreversible command cannot be assigned a new finite entry bound.
        # Issue a downgrade; if an older command later overwrites it, request brake again.
        if any(z['val'][0]>=1-1e-8 and z['val'][1]<=1e-8 for z in pending[j]):return
        issue=max(at,last_entry[j]+CLOCK.hold-CLOCK.physical_min)
        log(at,'FALLBACK_SCHEDULE',j,issue=issue,token=int(rev[j]),generation=int(gen),source='entry_fault_brake')
        push(issue,0,'DISPATCH',dict(j=j,val=[1.,0.],token=int(rev[j]),gen=gen,source='entry_fault_brake',origin=at))
    for j in range(n):
        z=certify(boxes[j+1],boxes[j],initial(x[j+1,1],*x[j+1,2:4],drive=x[j+1,9]),initial(x[j,1],*x[j,2:4],drive=x[j,9]),[(-1.,1.,0.)],0,gap0-.24,mode,rolling=True)
        if not calibration_ok:z.update(status='UNKNOWN',reason='empty_calibration_set')
        init_cert.append(z['status']=='CERTIFIED');valid[j]=init_cert[-1]
        log(0,'INITIAL',j,status=z['status'],reason=z['reason'],closure=z['closure'])
    for it in range(N+1):
        t=round(it*dt,9);cmd[0]=leader_command(t,scene)
        if fault=='epoch_expired' and t>=5 and calibration_ok:
            calibration_ok=False;valid[:]=False;premise+=n
            for jj in range(n):
                log(t,'UNKNOWN',jj,reason='epoch_invalid');rev[jj]+=1;active[jj]=None
                push(max(t,last_entry[jj]+CLOCK.hold-CLOCK.physical_min),0,'DISPATCH',dict(j=jj,val=[1.,0.],token=int(rev[jj]),gen=max(0,int(t/.1)),source='epoch_brake',origin=t))
        if t>=4.5:q[:,4]=np.maximum(.49,q[:,4]-.0003*dt)  # bounded, gradual adhesion change
        if fault=='adhesion' and t>=5:q[1,4]=.24
        # Project immediately at the exogenous friction update, before the
        # actuator, sensor and integration paths see this new capacity.
        if t>=4.5:
            for vart in range(n+1):
                mass=constants(phases[vart])[0]
                scale=mass*q[vart,4]/1.2e6
                front=scale*x[vart,8]
                rear=scale*(9.81*np.sqrt(1-q[vart,9]**2)-x[vart,8])
                x[vart,6]=max(-front,min(front,x[vart,6]))
                x[vart,7]=max(-rear,min(rear,x[vart,7]))
        # READY, dispatched commands and expiries are separate event paths.
        event_begin=time.perf_counter_ns()
        while queue and queue[0][0]<=t+1e-9:
            at,prio,seq,typ,p=heapq.heappop(queue);j=p['j'];i=j+1
            if typ=='RX':
                if p['stamp']>=packet[j]['t']:packet[j]=dict(t=p['stamp'],x=p['x'])
                log(at,'RX',j,stamp=p['stamp']);wire+=16;continue
            if typ=='READY':
                log(at,'READY',j,generation=p['gen'],origin=p['origin'],work_ms=p['work_ms'])
                if executor=='brake':reject(at,j,'boundary_brake',p['gen']);continue
                if entry_fault[j]:reject(at,j,'entry_fault_unresolved',p['gen']);continue
                if not calibration_ok:reject(at,j,'invalid_calibration_set',p['gen']);continue
                if p['gen']<=generation[j]:reject(at,j,'out_of_order',p['gen']);continue
                if executor=='stale':
                    val=p['nominal'][0];push(at+entry[p['gen'],j],1,'ENTRY',dict(j=j,val=val,token=-1,gen=p['gen'],source='stale',issue=at));generation[j]=p['gen'];continue
                if at>p['origin']+CLOCK.ready+1e-9:reject(at,j,'late_completion',p['gen']);continue
                if p['revision']!=rev[j]:reject(at,j,'history_changed',p['gen']);continue
                if not p['information_ok']:reject(at,j,'sensor_inconsistent',p['gen']);continue
                if fault=='epoch_expired' and p['origin']+(p['answer']['r'] if p['answer'] else 0)>5:reject(at,j,'epoch_horizon',p['gen']);continue
                if p['answer'] is None:reject(at,j,'certificate_unknown',p['gen']);continue
                ans=p['answer'];earliest=max(at,last_entry[j]+CLOCK.hold-CLOCK.physical_min)
                pending_latest=max([z['latest'] for z in pending[j]],default=-1.)
                earliest=max(earliest,pending_latest+CLOCK.hold-CLOCK.physical_min)
                if fault=='hold_conflict' and 4<t<7:earliest=max(earliest,last_entry[j]+.18)
                if earliest+CLOCK.latest>p['origin']+CLOCK.takeover+1e-9:reject(at,j,'entry_or_hold_window',p['gen']);continue
                newexp=CLOCK.expiry(p['origin'],ans['r'])
                if CLOCK.replace(p['origin'],ans['r'],at,last_entry[j],pending_latest,ans['commands'][2][0]) is None:reject(at,j,'insufficient_dwell',p['gen']);continue
                rev[j]+=1;token=int(rev[j]);generation[j]=p['gen'];expiry[j]=newexp;origins[j]=p['origin'];active[j]=ans
                accepted+=1;valid[j]=True
                # The installed contract covers the whole prelude from original SENSE.
                certs.append(dict(j=j,token=token,origin=p['origin'],install=at,expiry=newexp,gap=p['gap'],
                                  xf=p['xf'].tolist(),xp=p['xp'].tolist(),commands=ans['commands'],prelude=ans['prelude'],method=mode,
                                  margin=ans['margin'],closure=ans['closure'],family=ans['family'],alpha=ans['alpha'],generation=p['gen']))
                log(at,'ACCEPT',j,token=token,generation=p['gen'],origin=p['origin'],expiry=newexp,margin=ans['margin'],family=ans['family'])
                push(earliest,0,'DISPATCH',dict(j=j,val=ans['first'],token=token,gen=p['gen'],source='first',origin=p['origin']))
                for change in ans['commands'][2:-1]:
                    push(p['origin']+change[0],0,'DISPATCH',dict(j=j,val=list(change[1:]),token=token,gen=p['gen'],source='tail',origin=p['origin']))
                push(newexp-CLOCK.latest,0,'DISPATCH',dict(j=j,val=[1.,0.],token=token,gen=p['gen'],source='brake',origin=p['origin']))
                push(newexp,9,'EXPIRY',dict(j=j,token=token,gen=p['gen']))
                continue
            if typ=='DISPATCH':
                if p['token']!=rev[j]:continue
                delta=float(entry[min(p['gen'],T-1),j]);actual_delta=delta
                if fault=='entry_delay' and 5<at<5.2:actual_delta=.20
                identifier=seq;pending[j].append(dict(id=identifier,latest=at+CLOCK.physical_max,val=p['val']))
                log(at,'DISPATCH',j,token=p['token'],generation=p['gen'],source=p['source'],entry_lo=at+CLOCK.physical_min,entry_hi=at+CLOCK.physical_max,c=p['val'][0],d=p['val'][1])
                push(at+actual_delta,1,'ENTRY',dict(**p,issue=at,pending_id=identifier,delay=actual_delta))
                push(at+CLOCK.physical_max+dt,8,'ENTRY_CHECK',dict(j=j,pending_id=identifier,gen=p['gen']))
                continue
            if typ=='ENTRY_CHECK':
                if any(z['id']==p['pending_id'] for z in pending[j]):
                    valid[j]=False;premise+=1;log(at,'UNKNOWN',j,reason='entry_timeout')
                    if not entry_fault[j]:
                        entry_fault[j]=True;rev[j]+=1;active[j]=None
                    entry_fault_brake(at,j,p['gen'])
                continue
            if typ=='ENTRY':
                pending[j]=[z for z in pending[j] if z['id']!=p.get('pending_id')]
                # Once dispatched, even an old token cannot be silently cancelled.
                new=np.array(p['val']);change=float(np.max(abs(new-cmd[i])))
                if change>1e-8:
                    if at<last_entry[j]+CLOCK.hold-1e-8 and executor!='stale':premise+=1;valid[j]=False;log(at,'UNKNOWN',j,reason='minimum_hold_violation')
                    switches+=1;tv+=float(np.sum(abs(new-cmd[i])));last_entry[j]=at
                cmd[i]=new;lastgen_applied[j]=p['gen']
                if p['source']=='tail':buffer_steps+=1
                log(at,'BRAKE' if p['source']=='brake' else 'ENTRY',j,token=p['token'],generation=p['gen'],source=p['source'],issue=p['issue'],c=new[0],d=new[1],valid=bool(valid[j]))
                if entry_fault[j]:
                    if not pending[j] and new[0]>=1-1e-8 and new[1]<=1e-8:
                        entry_fault[j]=False;rev[j]+=1
                        log(at,'RECOVERY',j,reason='pending_resolved_full_brake',token=int(rev[j]))
                    elif new[0]<1-1e-8 or new[1]>1e-8:
                        entry_fault_brake(at,j,p['gen'])
                continue
            if typ=='EXPIRY':
                if p['token']!=rev[j]:continue
                okay=cmd[i,0]>=1-1e-8 and cmd[i,1]<=1e-8
                if not okay:expiry_bad+=1;valid[j]=False
                log(at,'EXPIRY',j,token=p['token'],fulfilled=bool(okay));continue
        event_work_ms=(time.perf_counter_ns()-event_begin)/1e6
        if it%int(round(.1/dt))==0 and it<N:
            k=int(round(t/.1))
            for j in range(n):
                path_begin=time.perf_counter_ns()
                i=j+1;nn=noise[k,j];gm=x[j,0]-x[i,0]-12+.12*nn[0];vm=max(0,x[i,1]+.015*nn[1]);rm=x[j,1]-x[i,1]+.06*nn[2]
                z=x[i,2:4]+.012*nn[3:5];a=physical_rhs(t,x[i],cmd[i],q[i],phases[i])[1]+.015*nn[5]
                if fault=='pressure_sensor' and 5<=t<5.2:z[0]=1.3
                info_ok=bool(np.all(z>=-.012) and np.all(z<=1.012))
                xf=initial(vm,*np.clip(z,0,1),ve=.035,ze=.022,drive=x[i,9]+.08*nn[5],de=.08)
                age=max(0,t-packet[j]['t']);zp=packet[j]['x'][2:4]
                pl=np.maximum(0,zp-.015)*np.exp(-age/min(boxes[j][5,0],boxes[j][6,0]))
                pu=1-(1-np.minimum(1,zp+.015))*np.exp(-age/min(boxes[j][5,0],boxes[j][6,0]))
                xp=np.array([0.,0.,max(0,vm+rm-.075),max(0,vm+rm+.075),pl[0],pu[0],pl[1],pu[1],0.,2.5])
                proposals+=1;log(t,'SENSE',j,generation=k,gap_lower=gm-.12,pressure_front=z[0],pressure_rear=z[1])
                if not info_ok:
                    valid[j]=False;premise+=1;log(t,'UNKNOWN',j,reason='pressure_sensor_inconsistent')
                    rev[j]+=1;active[j]=None
                    safeissue=max(t,last_entry[j]+CLOCK.hold-CLOCK.physical_min,max([z['latest'] for z in pending[j]],default=-1.)+CLOCK.hold-CLOCK.physical_min)
                    push(safeissue,0,'DISPATCH',dict(j=j,val=[1.,0.],token=int(rev[j]),gen=k,source='unknown_brake',origin=t))
                oldcmd=[cmd[i].tolist(),[1.,0.]]+[z['val'] for z in pending[j]]
                if active[j]:oldcmd += [list(z[1:]) for z in active[j]['commands']]
                start=time.perf_counter()
                sequence=ctrs[j].solve(gm,rm,vm,a,-5.8*cmd[i,0]+cmd[i,1])
                qpms=1000*(time.perf_counter()-start)
                if sequence is None:
                    u=float(np.clip(.18*(gm-4-1.6*vm)+.9*rm-1.2*a,-5.8,1.8));sequence=np.full(14,u)
                nominal=np.array([command(float(u),vm) for u in sequence])
                answer,timing=plan(boxes[i],boxes[j],xf,xp,gm-.12,oldcmd,nominal,executor,mode,fixed) if executor not in ('brake','stale') and info_ok and calibration_ok else (None,dict(certificate_ms=0.,certificate_calls=0,work_cells=0))
                period=4 if scene=='Eb' else 2
                if k%period==0:
                    wire+=104;log(t,'REQUEST',j,bytes=8);log(t,'DATA',j,bytes=96)
                    if not(7<=t<9.5) and loss[k,j]>.12:
                        pkt=x[j].copy();pkt[1]+=.015*nn[1];pkt[2:4]+= .012*nn[3:5]
                        push(t+.02+.005*j,2,'RX',dict(j=j,stamp=t,x=pkt))
                payload=dict(j=j,gen=k,origin=t,revision=int(rev[j]),answer=answer,nominal=nominal,
                             information_ok=info_ok,xf=xf,xp=xp,gap=gm-.12)
                # Actual encode/decode path is part of the timed online work.
                payload=json.loads(json.dumps(payload,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x))
                payload['xf']=np.array(payload['xf']);payload['xp']=np.array(payload['xp'])
                workms=(time.perf_counter_ns()-path_begin)/1e6+event_work_ms/n
                payload['work_ms']=workms
                lat=workms/1000 if measured else float(delays[k,j])
                if 7<=t<9.5:lat+=3. # network outage; not fabricated solver execution time
                enqueue_begin=time.perf_counter_ns()
                push(t+lat,3,'READY',payload)
                enqueue_ms=(time.perf_counter_ns()-enqueue_begin)/1e6
                timings.append(dict(t=t,j=j,qp_ms=qpms,total_ms=workms,enqueue_ms=enqueue_ms,
                                    other_path_ms=max(0.,workms-qpms-timing['certificate_ms']),
                                    event_queue_ms=event_work_ms/n,completion_delay_s=lat,**timing))

        states[it]=x
        gap=x[:-1,0]-x[1:,0]-12;mingap=min(mingap,float(gap.min()));violduration+=dt*float(np.sum(gap<4-1e-7)) if it<N else 0
        if it%int(round(.02/dt))==0:
            samples.append(np.r_[t,x.ravel()]);commands_log.append(cmd.copy());exp_log.append(expiry.copy()-t)
            for ii in range(n+1):
                dd=diagnostics(t,x[ii],cmd[ii],q[ii],phases[ii]);bb=np.column_stack([q[ii],q[ii]])
                ref=net_bounds(x[ii,2],x[ii,2],x[ii,3],x[ii,3],x[ii,9],x[ii,9],bb)[0]-q[ii,8]*x[ii,1]**2-9.81*q[ii,9]
                al,au=ref-1.375,ref+.775
                if x[ii,1]<=0:al=max(0.,al);au=max(0.,au)
                residual_excess=max(residual_excess,al-dd[0],dd[0]-au)
                friction_excess=max(friction_excess,abs(dd[2])-q[ii,4]*dd[4],abs(dd[3])-q[ii,4]*dd[5])
                load_error=max(load_error,abs(dd[4]+dd[5]-constants(phases[ii])[0]*9.81*np.sqrt(1-q[ii,9]**2)))
            aa=np.array([physical_rhs(t,x[i],cmd[i],q[i],phases[i])[1] for i in range(n+1)]);acc_log.append(aa)
        if it==N:break
        moving=x[1:,1]>.04;full=cmd[1:,0]>.999
        movingtime+=dt*np.sum(moving);movingbrake+=dt*np.sum(moving&full);demand+=dt*np.sum(cmd[1:,0]);normal+=dt*np.sum(moving&~full)
        holdtime+=dt*np.sum(moving&~full & np.array([a is not None and a['family']=='held' for a in active]))
        tailtime+=dt*np.sum(moving&~full & np.array([a is not None and a['family']=='predictive' for a in active]))
        x=fleet_step(t,x,cmd,q,phases,dt)
    data=np.array(samples);Y=data[:,1:].reshape(-1,n+1,10);gaps=Y[:,:-1,0]-Y[:,1:,0]-12
    acc=np.array(acc_log);jerk=np.diff(acc,axis=0)/.02
    result=dict(tag=tag,seed=seed,scene=scene,method=method,n=n,duration=duration,dt=dt,fault=fault,measured=measured,
        legacy_excess_20ms=residual_excess,initial_speed=speed,friction_excess=friction_excess,load_sum_error_N=load_error,calibration_sha256=calibration_sha,calibration_conditioned=('_cal_' in method),
        initial_certified=bool(all(init_cert)),initial_certified_links=int(sum(init_cert)),min_gap=mingap,min_guarded_gap=mingap-20*dt*dt/8,
        gap_violation_duration=violduration,certified_violation=bool(all(init_cert) and premise==0 and executor!='stale' and mingap<4-1e-6),
        premise_violations=premise,expiry_breaches=expiry_bad,proposals=proposals,accepted=accepted,rejected=rejected,acceptance_rate=accepted/max(1,proposals),
        buffer_steps=buffer_steps,speed_rmse=float(np.sqrt(np.mean(np.diff(Y[:,:,1],axis=1)**2))),
        gap_rmse=float(np.sqrt(np.mean((gaps-4-1.6*Y[:,1:,1])**2))),moving_brake_s=float(movingbrake),brake_demand_s=float(demand),
        normal_moving_s=float(normal),moving_vehicle_s=float(movingtime),normal_moving_duty=float(normal/max(1e-12,movingtime)),normal_duty=float(normal/(n*duration)),held_s=float(holdtime),tail_s=float(tailtime),
        command_switches=switches,command_TV=tv,jerk_rms=float(np.sqrt(np.mean(jerk[:,1:]**2))),actual_bytes=wire,
        total_p99_ms=float(np.quantile([z['total_ms']+z['enqueue_ms'] for z in timings],.99)),qp_p99_ms=float(np.quantile([z['qp_ms'] for z in timings],.99)),
        certificate_p99_ms=float(np.quantile([z['certificate_ms'] for z in timings],.99)),tape_sha256=tape_digest,wall_s=time.perf_counter()-begin)
    np.savez_compressed(out/(tag+'.npz'),trace=data,states=states,commands=np.array(commands_log),expiry=np.array(exp_log),acceleration=acc,
                        truth_parameters=q_initial,final_truth_parameters=q,information_boxes=np.array(boxes),phases=phases,initial_certified=np.array(init_cert))
    for name,values in [('events',events),('certificates',certs),('timing',timings)]:
        with (out/(tag+'.'+name+'.jsonl')).open('w',encoding='utf-8') as f:
            for row in values:f.write(json.dumps(row,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())+'\n')
    dest.write_text(json.dumps(result,indent=2));return result

