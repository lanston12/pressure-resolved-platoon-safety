"""Verify the manifest, rebuild all numerical table entries and paired effects."""
from pathlib import Path
import csv,json,sys,hashlib,numpy as np,collections
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from analyze import effects
from conditioning import condition_impulses,information_box
D=ROOT/'results/frozen'
def load(k):return list(csv.DictReader((D/(k+'.csv')).open(encoding='utf-8-sig')))
def pick(r,**kw):return [x for x in r if all(x[k]==str(v) for k,v in kw.items())]
def col(r,k):return np.array([float(x[k]) for x in r])
def avg(r,k):return float(col(r,k).mean())
def ok(r):return len(pick(r,status='CERTIFIED'))
def main():
 m=ROOT/'MANIFEST.sha256'
 for line in m.read_text().splitlines():
  h,name=line.split('  ',1);assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
 print('Manifest verified',len(m.read_text().splitlines()))
 cfg=json.loads((ROOT/'configs/protocol.json').read_text())
 print('Parameters',cfg['certifier'])
 c1=load('C1_CASES')
 for k in ['rect','coupled','split1','split2','net0','net1']:
  r=pick(c1,method=k);assert len(r)==136
  print(k,'excess, admitted, cells',avg(r,'conservatism'),ok(r),avg(r,'work_cells'))
 assert abs(np.load(D/'case107.npz')['closure'].max()-6.49673638)<1e-7
 for k in ['nominal','boundary','out_of_domain']:
  r=pick(load('R8_PHYSICAL_CASES'),method='Net0_prior',kind=k)
  print('empirical',k,len(r),ok(r),avg(r,'excess'),max(col(r,'residual_excess')),max(col(r,'position_excess')))
 for k in ['nominal','reversal','low_speed','outside']:
  for m in ['split_prior','net_prior','net_conditioned']:
   r=pick(load('physical'),method=m,kind=k)
   print('momentum',m,k,len(r),ok(r),avg(r,'excess'),avg(r,'cells'),sum(col(r,'max_endpoint_excess')>1e-7))
   if k!='outside':assert np.max(col(r,'max_endpoint_excess'))<1e-7
 for level in range(-1,3):
  c=pick(load('R8_CONDITIONING'),level=level);r=pick(load('R8_CONDITIONING_HOLDOUT'),level=level)
  assert level<0 or len(pick(c,true_cell_retained_OFFLINE='True'))==64
  print('level',level,'gain, excess, admitted',avg(c,'K_width') if c else 1.8,avg(r,'excess'),ok(r))
 z=np.load(D/'history_example.npz');h,c,reason=condition_impulses(z['sensors'],information_box(0))
 assert len(c)==96 and reason=='ok'
 r=load('history');assert len(pick(r,retained='True',cells=96))==60
 agg=[r for r in load('C3_RUNS') if 780001<=int(r['seed'])<=780030 and r['dt']=='0.005' and 'gNone' in r['tag'] and not r['fault']]
 guarded=[x for x in agg if x['method']!='stale' and x['initial_certified']=='True']
 assert len(agg)==1260 and len(guarded)==1170
 print('aggregate',len(agg),len(guarded),min(col(guarded,'min_guarded_gap')))
 for k in ['C3_PAIRED_EFFECTS','R8_PAIRED_EFFECTS']:
  for x in load(k):
   if x.get('scene','equal_case')=='equal_case' and x.get('contrast','executor_net_cal') in ['net_prior_D','executor_net_cal'] and x['metric'] in ['command_switches','moving_brake_s','speed_rmse','total_p99_ms','normal_moving_duty','gap_rmse']:
    print(k,x['A'],x['B'],x['metric'],x['mean'],x['halfwidth95'])
 old=pick(load('R8_SIL_RUNS'),group='formal_simulation')
 assert len(old)==80 and sum(col(pick(load('R8_FULLSTEP_AUDIT'),group='formal_simulation'),'residual_excess')>1e-7)==53
 runs=load('runs');main=pick(runs,group='common')
 assert len(runs)==106 and len(main)==80
 for r in [old,main]:
  for method in cfg['methods']:
   s=pick(r,method=method);print('fleet',method,len(pick(s,initial_certified='True')),min(col(s,'min_gap')),*[avg(s,k) for k in ['moving_brake_s','command_switches','speed_rmse','gap_rmse','total_p99_ms']])
 for x in main:
  for k,v in list(x.items()):
   try:x[k]=float(v)
   except ValueError:pass
 for q in effects(main,cfg['methods']):
  f=pick(load('paired'),B=q['B'],metric=q['metric'])[0]
  assert max(abs(q[k]-float(f[k])) for k in ['mean','lower','upper','halfwidth95'])<1e-8
  print(q['B'],q['metric'],q['mean'],q['halfwidth95'])
 assert sum(col(main,'relevant_entries'))==3555 and sum(col(main,'installed'))==68375
 for k in ['clock_mismatches','hold_violations','info_excess','active_closure_excess','history_excess','expiry_breaches']:assert max(col(main,k))<1e-7
 print(collections.Counter(col(load('entry_margins'),'margin_ms')))
 m=np.load(D/'measured.npz')
 for k in m.files:print('pooled',k,len(m[k]),np.quantile(m[k],[.5,.99,1]))
 host=load('R8_HOST_EXECUTOR')
 assert sum(int(x['worker_start_ns'])<=int(x['dispatch_ns'])<int(x['worker_finish_ns']) for x in host)==5
 print('PASS. Timing records are observations on the original host.')
if __name__=='__main__':main()
