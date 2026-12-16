"""Independent four-digit flexion simulation; no serial interfaces."""
import numpy as np
from functools import lru_cache
from hand_sim import Hand,mj,unit
from pair_hand import PairHand,motor_targets,closure
from index_only import index_curl,curve
from math import acos,degrees

def finger_curl(p,k):
    z=unit(p[9]-p[0])
    x=unit(np.cross(z,p[5]-p[0]))
    links=np.diff(p[k:k+4],axis=0)
    a=links@z
    b=links@x
    if np.min(np.hypot(a,b))<.006:raise ValueError('foreshortened finger')
    t=np.unwrap(np.arctan2(b,a))
    bend=degrees(.7*abs(t[1]-t[0])+.3*abs(t[2]-t[1]))
    return float(np.clip((bend-5.)/55.,0.,1.)),float(bend)

def thumb_curl(p):
    # Only thumb's own intersegment flexion; ignore opposition/aperture and
    # attachment orientation as input. The model has its own two-motor path.
    a,b,c=(unit(v) for v in np.diff(p[1:5],axis=0))
    bend=degrees(.40*acos(float(np.clip(a@b,-1.,1.)))+.60*acos(float(np.clip(b@c,-1.,1.))))
    return float(np.clip((bend-9.)/55.,0.,1.)),float(bend)

def measure(points):
    p=np.asarray(points,dtype=float)
    if p.shape!=(21,3) or not np.isfinite(p).all():raise ValueError('landmarks')
    f=np.full(4,np.nan)
    d=np.full(4,np.nan)
    for i,fn in enumerate([index_curl,lambda p:finger_curl(p,9),lambda p:finger_curl(p,13),thumb_curl]):
        try:f[i],d[i]=fn(p)
        except ValueError:pass
    return f,d

@lru_cache(maxsize=2)
def track(side):
    # This preserves the incumbent index table byte-for-byte, including its start.
    goldslice,goldpts,_=curve(side)
    h=PairHand(side)
    runs=[]
    for f in np.linspace(0,1,49):
        q=motor_targets(side,np.full(4,f))
        for _ in range(8):
            why=h.drive(q,1/30)
            if why!='OK':raise RuntimeError(why)
        if closure(h)>.05:raise RuntimeError('sample linkage')
        v=h.cfg.q.copy();v[goldslice]=goldpts[len(runs)]
        runs.append(v)
    slices=[]
    for j in range(4):
        start=int(h.m.jnt_qposadr[h.jids[2*j]])
        stop=int(h.m.jnt_qposadr[h.jids[2*(j+1)]]) if j<3 else h.m.nq
        sl=slice(start,stop);slices.append(sl)
        # Confirm every link belongs to exactly one finger or the fixed wrist.
        def group(b):
            motor_bodies={int(h.m.jnt_bodyid[h.jids[k]]):k//2 for k in range(8)}
            while b:
                if b in motor_bodies:return motor_bodies[b]
                b=int(h.m.body_parentid[b])
            return None
        for e in range(h.m.neq):
            p,q=(group(int(h.m.site_bodyid[int(a[e])])) for a in (h.m.eq_obj1id,h.m.eq_obj2id))
            if p is not None and q is not None and p!=q:raise RuntimeError('cross-finger equality')
    table=np.array(runs)
    h.close()
    return slices,table

class FlexFour(Hand):
    def __init__(self,s):
        super().__init__(s)
        self.slices,self.table=track(s)
        self.qvel=np.empty(self.m.nv)
        self.cfg.update(self.table[0].copy())
        self.has_pose=True
    def reset(self):
        super().reset()
        self.fractions=np.zeros(4)
        self.upstream_deg=np.zeros(4)
        self.valid=np.zeros(4,dtype=bool)
        if hasattr(self,'table'):self.cfg.update(self.table[0].copy())
    def step(self,gate,dt,points=None):
        if gate is None:return 'HOLD'
        try:src,self.upstream_deg=measure(points)
        except ValueError:return 'BAD INPUT'
        self.valid=np.isfinite(src)
        if not np.any(self.valid):return 'NO VALID FINGER'
        src=np.where(self.valid,src,self.fractions)
        dt=float(np.clip(dt,1/120,1/20))
        old=self.cfg.q.copy()
        s=self.fractions.copy()
        # Same response as index trial, up to 2.40 fraction/s. The model's
        # worst slope is calibrated and this preserves the original motor 3.5rad/s.
        s+=np.clip((src-s)*(1.-np.exp(-dt*14.)),-2.40*dt,2.40*dt)
        s=np.clip(s,0.,1.)
        output=old.copy()
        for j,sl in enumerate(self.slices):
            if not self.valid[j]:continue
            i=min(47,int(s[j]*48.));f=s[j]*48.-i
            a=old.copy();b=old.copy()
            a[sl]=self.table[i,sl];b[sl]=self.table[i+1,sl]
            mj.mj_differentiatePos(self.m,self.qvel,1.,a,b)
            mj.mj_integratePos(self.m,a,self.qvel,f)
            output[sl]=a[sl]
        q=output[self.adr]
        if np.max(abs(q-old[self.adr]))>3.5*dt+1e-5:return 'MOTOR RATE'
        if np.any(q<self.bounds[:,0]-1e-6) or np.any(q>self.bounds[:,1]+1e-6):return 'MOTOR RANGE'
        self.cfg.update(output)
        if closure(self)>.10:
            self.cfg.update(old)
            return 'CLOSURE'
        self.fractions=s
        return 'OK'
