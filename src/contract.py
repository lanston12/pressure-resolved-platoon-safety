"""All dispatch times are relative to a common sensing origin, in s."""
from dataclasses import dataclass
import numpy as np
@dataclass(frozen=True)
class Clock:
    sense: float=.002
    jitter: float=.005
    physical_min: float=.010
    physical_max: float=.030
    hold: float=.020
    ready: float=.080
    takeover: float=.150
    @property
    def latest(self):return self.physical_max+self.jitter
    def expiry(self,origin,r):return origin+r-self.sense
    def issue(self,r):return r-self.sense-self.latest
    def replace(self,origin,r,ready,last,pending,next_change):
        if ready<origin or ready>origin+self.ready+1e-10:return None
        t=max(ready,last+self.hold-self.physical_min,pending+self.hold-self.physical_min)
        last_possible=t+self.latest
        limit=min(origin+self.takeover,origin+next_change+self.physical_min-self.hold)
        return t if last_possible<=limit+1e-10 else None
    def validate(self,a,r,prelude=None):
        if not np.isfinite(r) or r<0 or a.ndim!=2 or a.shape[1]!=3 or len(a)==0 or not np.isfinite(a).all():return False
        if a[0,0]>0 or np.any(np.diff(a[:,0])<0) or not np.array_equal(a[-1,1:],[1.,0.]):return False
        if np.any(a[:,1:]<0) or np.any(a[:,1]>1) or np.any(a[:,2]>2.5):return False
        if len(a)==1:return prelude is None
        if a[1,0]<0 or a[-1,0]>self.issue(r)+1e-10:return False
        if np.any(np.diff(a[1:,0])+self.physical_min-self.latest<self.hold-1e-10):return False
        if prelude is not None:
            p=np.asarray(prelude,float)
            if p.shape!=(5,) or not np.isfinite(p).all() or len(a)<3:return False
            if not (0<=p[0]<=min(self.takeover,a[2,0]+self.physical_min-self.hold)+1e-10 and 0<=p[1]<=p[2]<=1 and 0<=p[3]<=p[4]<=2.5):return False
            if not (p[1]<=min(a[0,1],a[1,1]) and p[2]>=max(a[0,1],a[1,1]) and p[3]<=min(a[0,2],a[1,2]) and p[4]>=max(a[0,2],a[1,2])):return False
        return True
CLOCK=Clock()
