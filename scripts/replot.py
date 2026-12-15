"""Plot from the shipped data, using a fixed layout at IEEE column widths."""
from pathlib import Path
import numpy as np,csv,argparse,os,collections
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from matplotlib.ticker import MaxNLocator
root=Path(__file__).resolve().parents[1];d=root/'results/frozen'
def read(name):return list(csv.DictReader((d/(name+'.csv')).open(encoding='utf-8-sig')))
def nums(rs,k):return np.array([float(r[k]) for r in rs])
opt=argparse.ArgumentParser()
opt.add_argument('--out',type=Path,default=root/'outputs/figures')
opt.add_argument('--png',action='store_true',help='Also export 600 dpi backups')
args=opt.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
os.environ['SOURCE_DATE_EPOCH']='1797292800'
blue='#165983';red='#ad4516';ink='#182f3d';teal='#007062';gray='#657681';light='#e5ebef'
mpl.rcParams.update({'font.size':7.5,'axes.labelsize':7.5,'axes.titlesize':8,'axes.titleweight':'bold','axes.titlecolor':ink,
 'axes.linewidth':.55,'lines.linewidth':1.15,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':gray,
 'xtick.major.size':2.2,'ytick.major.size':2.2,'xtick.major.pad':2,'ytick.major.pad':2,'axes.labelpad':2,'axes.titlepad':4,
 'legend.fontsize':6.8,'legend.frameon':False,'legend.handlelength':1.7,'legend.handletextpad':.45,'legend.columnspacing':.9,
 'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42,'mathtext.fontset':'dejavusans','text.color':ink,
 'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,'pdf.compression':9})
def panels(nrow,ncol,h,w=7.1):
 f,a=plt.subplots(nrow,ncol,figsize=(w,h),layout='constrained',squeeze=False)
 f.get_layout_engine().set(w_pad=.035,h_pad=.035,wspace=.035,hspace=.07)
 for ax in a.flat:
  ax.set_axisbelow(True);ax.grid(axis='y',color=light,lw=.5)
  ax.yaxis.set_major_locator(MaxNLocator(nbins=4,min_n_ticks=3))
 return f,a.ravel()
def title(ax,s):ax.set_title(s,loc='left')
def save(f,s):
 f.savefig(out/(s+'.pdf'),metadata={'Creator':'Matplotlib','Author':None})
 if args.png:f.savefig(out/(s+'.png'),dpi=600)
 plt.close(f);print(s,flush=True)
def legend(a,**kw):a.legend(borderaxespad=.15,**kw)
def curve(a,x,y,c=blue,style='-',**kw):a.plot(x,y,color=c,ls=style,**kw)
f,a=plt.subplots(figsize=(7.1,1.72));f.subplots_adjust(0,0,1,1);a.set(xlim=(0,7.1),ylim=(0,1.72));a.axis('off')
def block(x,y,w,h,line1,line2,color=blue):
 a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015,rounding_size=0.055',fc={teal:'#e7f4f1',blue:'#eaf1f7',red:'#fcf0e8',ink:'#f2f5f6'}[color],ec=color,lw=.8))
 a.text(x+w/2,y+h*.67,line1,ha='center',va='center',weight='bold',color=color,fontsize=8)
 a.text(x+w/2,y+h*.29,line2,ha='center',va='center',fontsize=7.3)
def arrow(x,y,u,v,c=ink):
 a.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=8.4,color=c,lw=.85,shrinkA=0,shrinkB=0))
block(.03,1.21,1.47,.47,'Calibration records','Pressure, drive, motion',teal)
block(1.81,1.21,1.46,.47,'Consistency test','Static parameter cells',teal)
block(.03,.46,1.47,.47,'Vehicle sensors','Gap, speed, axle states')
block(1.81,.46,1.46,.47,'Candidate plans','Predictor and fallback')
block(3.59,.46,1.65,.47,'Closure bound','Force or momentum')
block(5.55,.46,1.50,.47,'Actuator queue','Hold, entry, expiration',red)
block(3.59,1.21,1.65,.47,'Admissible domain','Epoch and rate bounds',teal)
block(5.55,1.21,1.50,.47,'Pending commands','Irreversible dispatch',red)
for x,u in [(1.52,1.78),(3.29,3.56)]:
 for y in [1.44,.695]:arrow(x,y,u,y)
arrow(5.26,.695,5.52,.695);arrow(4.42,1.19,4.42,.958,teal);arrow(6.31,.95,6.31,1.18,red)
a.plot([5.54,5.39,5.39,4.97],[1.44,1.44,1.08,1.08],c=red,lw=.85);arrow(4.97,1.08,4.97,.96,red)
a.plot([6.31,6.31,4.94],[.435,.184,.184],color=ink,lw=.9);a.plot([2.14,.77],[.184,.184],color=ink,lw=.9);arrow(.77,.184,.77,.43)
a.text(3.54,.184,'Applied inputs and vehicle dynamics',va='center',ha='center',weight='bold',fontsize=8)
save(f,'fig1_architecture')
z=np.load(d/'case107.npz');t=z['t'];y=z['closure'];p=y.argmax()
f,(a,b)=panels(1,2,1.73,3.5)
title(a,'(a) Relative travel');title(b,'(b) Outer bound')
curve(a,t,y);a.scatter([t[p],t[-1]],[y[p],y[-1]],c=[red,ink],s=11,zorder=4)
a.annotate(f'{y[p]:.3f}',xy=(t[p],y[p]),xytext=(1.2,7.55),color=red,fontsize=7.2,arrowprops=dict(arrowstyle='-',color=red,lw=.6))
a.annotate(f'{y[-1]:.3f}',xy=(t[-1],y[-1]),xytext=(7.2,2.6),fontsize=7.2,arrowprops=dict(arrowstyle='-',color=ink,lw=.6))
a.set(ylim=(0,8.6),ylabel='Closure (m)')
curve(b,z['tb'],z['upper'],red,'--',label='Net 0');curve(b,t,y,label='Simulated');b.set_ylim(-1,73);legend(b,loc='center right',bbox_to_anchor=(1.03,.39))
for a in [a,b]:a.set(xlabel='Time (s)',xticks=[0,5,10],xlim=(-.3,14))
save(f,'fig2_closure')
hist=read('C2_Calibration_Measurements');obs=[x for x in hist if x['pair_id']==x['vehicle']==x['calibration_episode']=='1']
f,(a,b,c)=panels(1,3,1.96)
title(a,'(a) Historical maneuver')
for k,co,st,lab in [('measured_zf',blue,'-','Front'),('measured_zr',red,'--','Rear')]:curve(a,nums(obs,'time_s'),nums(obs,k),co,st,marker='o',ms=2.1,label=lab)
a.set(xlabel='Time (s)',ylabel='Normalized pressure',ylim=(0,.58));legend(a,loc='upper center',ncol=2)
title(b,'(b) Gain uncertainty')
rs=read('R8_CONDITIONING');data=[nums([q for q in rs if q['level']==str(i)],'K_width') for i in range(3)]
for i,arr in enumerate(data):
 j=np.arange(1,len(arr)+1);curve(b,j,np.sort(arr),[blue,red,teal][i],['-','--',':'][i],label=['Sync.','2 ms','5 ms'][i],lw=1.4)
b.axhline(1.8,c=ink,lw=.75,ls='-.');b.set(xticks=[1,16,32,48,64],ylim=(0,1.94),xlabel='Vehicle rank within level',ylabel='Width (m/s²)');legend(b,loc='lower right',ncol=1)
title(c,'(c) Holdout decisions')
rs=read('R8_CONDITIONING_HOLDOUT')
x=[sum(q['level']==str(i) and q['status']=='CERTIFIED' for q in rs) for i in [-1,0,1,2]]
c.barh([3,2,1,0],x,color=[gray,blue,red,teal],height=.55)
for i,v in enumerate(x):c.text(v+.3,3-i,str(v),va='center',fontsize=7.5)
c.set(xlim=(0,14.5),xticks=[0,4,8,12],xlabel='Admitted pairs out of 32',yticks=[3,2,1,0],yticklabels=['Prior','Sync.','2 ms','5 ms']);c.grid(False)
save(f,'fig3_history')
z=np.load(d/'fleet_example.npz');t=z['t'];v=z['speed'];g=z['gaps']
f,(a,b,c,e,h,j)=panels(2,3,3.48)
for ax in [a,b,c,e,h]:
 ax.axvspan(7,9.5,fc='#dbe2e6',zorder=-2);ax.set(xlim=(0,24),xticks=[0,6,12,18,24])
title(a,'(a) Six-vehicle motion')
a.fill_between(t,v[:,1:].min(1),v[:,1:].max(1),color='#b3cfde',label='Followers')
curve(a,t,v[:,0],ink,'--',label='Leader');curve(a,t,v[:,1],blue,label='F1',lw=.8)
a.set(ylabel='Speed (m/s)',ylim=(-1,23));legend(a,ncol=3,loc='upper left',handlelength=1.05)
title(b,'(b) Five net gaps')
b.fill_between(t,g.min(1),g.max(1),color='#b3cfde');curve(b,t,g.min(1),blue,label='Minimum')
b.axhline(4,c=red,ls='--',lw=1,label='4 m');b.set(ylabel='Gap (m)',ylim=(0,g.max()*1.32));legend(b,ncol=2,loc='upper left')
title(c,'(c) F1 pressure')
for i in range(2):curve(c,t,z['axles'][:,i],[blue,red][i],['-','--'][i],label=['Front','Rear'][i])
c.set(ylabel='Normalized pressure',ylim=(-.05,1.43));legend(c,loc='upper left',ncol=2)
title(e,'(d) F1 drive')
curve(e,t,z['cmd'][:,1],gray,':',label='Request');curve(e,t,z['drive'],teal,label='Realized')
e.set(xlabel='Time (s)',ylabel='Drive (m/s²)',ylim=(-.1,2.7));legend(e,loc='upper left',ncol=2)
title(h,'(e) F1 time to expiration')
h.axhline(0,c=red,lw=.85,ls='--');curve(h,t,np.where(z['expiry']<100,z['expiry'],np.nan),lw=.8)
h.set(xlabel='Time (s)',ylabel='Time left (s)',ylim=(-2.8,1.6))
title(j,'(f) F2 delayed entry')
rows=read('entry_fault');labels=['DISPATCH','UNKNOWN','ENTRY','RECOVERY','ACCEPT']
for i,k in enumerate(labels):
 xx=[float(r['t']) for r in rows if r['event']==k and float(r['t'])<=5.32]
 j.scatter(xx,[4-i]*len(xx),marker=['>','x','o','D','s'][i],s=16,color=[ink,red,blue,teal,ink][i],zorder=4)
j.axvspan(5.05,5.25,fc='#fae5d8',zorder=-2);j.set(yticks=[4,3,2,1,0],yticklabels=['Dispatch','Unknown','Entry','Recovery','Accept'],xlabel='Time in fault run (s)',xlim=(4.99,5.33),ylim=(-.5,4.5),xticks=[5,5.1,5.2,5.3])
save(f,'fig4_fleet')
f,axes=panels(1,3,1.65)
rr=read('paired')
for k,ax,lab,unit in zip(['command_switches','moving_brake_s','total_p99_ms'],axes,['(a) Command switches','(b) Moving full brake','(c) Path 99th percentile'],['Difference (count)','Difference (vehicle-s)','Difference (ms)']):
 title(ax,lab);ax.axvline(0,c=gray,lw=.75,ls='--')
 for i,r in enumerate([r for r in rr if r['metric']==k]):
  ax.errorbar(float(r['mean']),2-i,xerr=float(r['halfwidth95']),fmt=['o','s','D'][i],ms=4,color=[ink,teal,red][i],capsize=2.8,lw=1.25)
 ax.set(ylim=(-.5,2.5),yticks=[2,1,0],yticklabels=['M4−M1','M4−M2','M4−M3'] if ax==axes[0] else [],xlabel=unit);ax.margins(x=.12)
save(f,'fig5_effects')
f,(a,b,c)=panels(1,3,2.03)
title(a,'(a) Remaining travel')
r=[x for x in read('physical') if x['method']=='net_prior']
for i in [8,20]:
 z=np.load(d/f'pair_{i:02}.npz');y=z['follower'];T=z['net_prior'][-1,0];k=round(T/.002)
 curve(a,y[k:,0]-T,y[k:,1]-y[k,1],[blue,red][i==20],['-','--'][i==20],label='Outside' if i==20 else 'Reversal')
a.axhline(4.64729192755684,c=ink,ls=':',lw=1.35);a.text(4.0,5.35,'Budget',fontsize=7)
a.set(xlabel='Time after transition (s)',ylabel='Distance (m)',ylim=(-.6,15),xlim=(-.15,8));legend(a,ncol=2,loc='upper left',handlelength=1.35)
title(b,'(b) Serial software paths');z=np.load(d/'measured.npz')
for k,col,ls,lab in [('tail',red,'--','M2'),('deadline',blue,'-','M4')]:
 w=np.sort(z[k]);b.step(w,np.arange(1,len(w)+1)/len(w),where='post',color=col,ls=ls,label=lab)
b.set(xscale='log',xlabel='Elapsed time (ms)',ylabel='Empirical fraction',ylim=(-.02,1.03),xticks=[1,2,5,10,20,50],xticklabels=['1','2','5','10','20','50']);b.minorticks_off();legend(b,loc='lower right')
title(c,'(c) Host-clock trials')
r=read('R8_HOST_EXECUTOR');start,end,disp,ex=[(nums(r,k)-nums(r,'origin_ns'))/1e6 for k in ['worker_start_ns','worker_finish_ns','dispatch_ns','expiry_ns']]
a0=np.arange(1,len(r)+1);c.hlines(a0,start,end,colors=np.where(end>disp,red,blue),lw=1.5)
c.scatter(disp,a0,s=11,marker='|',c=ink);c.axvline(ex[0],color=ink,ls='--',lw=.75)
c.text(63.5,13.3,'Issue',ha='right',fontsize=7);c.text(105,13.3,'Expiry',ha='left',fontsize=7)
c.set(yticks=[1,4,8,12],ylim=(.4,14.6),xlim=(0,max(end)*1.06),xlabel='Time from origin (ms)',ylabel='Trial')
save(f,'fig6_evidence')
