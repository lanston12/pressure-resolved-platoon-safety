"""Fresh simulations. The shipped numerical observations are never overwritten."""
from pathlib import Path
import sys,os,json,time,concurrent.futures,traceback,argparse,datetime
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'checks')]
def job(kw):
    from closed_loop import simulate
    try:
        t=time.perf_counter();row=simulate(**kw)
        return dict(job=kw,tag=row['tag'],seconds=time.perf_counter()-t,status='completed')
    except Exception:return dict(job=kw,status='error',trace=traceback.format_exc())
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--full',action='store_true');ap.add_argument('--workers',type=int,default=3);ap.add_argument('--destination',type=Path)
    args=ap.parse_args()
    path=(args.destination or ROOT/'outputs'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S')).resolve()
    if path.exists():raise FileExistsError('Choose an unused output path')
    path.mkdir(parents=True);os.environ['PLATOON_OUTPUT']=str(path)
    from conditioning import fleet_calibration
    from quick_check import screen
    conf=json.loads((ROOT/'configs/protocol.json').read_text())
    speed,grid=screen();assert speed==conf['common_speed']
    (path/'speed_screen.json').write_text(json.dumps(grid,indent=2));jobs=[]
    methods=conf['methods'];seeds=conf['seeds'] if args.full else conf['seeds'][:1]
    for seed in seeds:
        fleet_calibration(seed,5)
        for scene in ['E','F'] if args.full else ['E']:
            for method in methods if args.full else methods[3:]:
                jobs.append(dict(seed=seed,scene=scene,method=method,speed=speed,group='common'))
    if args.full:
        for v,scenes,group in [(22.,['E','F'],'original'),(18.,['F'],'extension')]:
            for scene in scenes:
                for method in methods:jobs.append(dict(seed=seeds[0],scene=scene,method=method,speed=v,group=group))
        for gap in [24.,32.]:
            for method in methods:jobs.append(dict(seed=seeds[0],scene='E',method=method,speed=speed,group='critical',initial_gap=gap))
        for fault in ['pending_commands','hold_conflict','entry_delay','pressure_sensor','epoch_expired','adhesion']:
            jobs.append(dict(seed=seeds[0],scene='F',method=methods[3],speed=speed,group='fault',fault=fault))
    else:
        jobs.append(dict(seed=seeds[0],scene='E',method=methods[3],speed=22.,group='original'))
    rows=[];print('jobs',len(jobs),flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(job,jobs):
            rows.append(r);print(len(rows),r,flush=True)
            (path/'run_status.json').write_text(json.dumps(rows,indent=1))
    if any(z['status']!='completed' for z in rows):raise RuntimeError('Failed attempts saved in run_status.json')
    print('Closed loops complete',flush=True)
if __name__=='__main__':main()
