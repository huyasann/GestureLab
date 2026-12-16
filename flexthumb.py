"""Two-channel thumb simulation; keep the other three operations identical to Flex4."""
import numpy as np
from functools import lru_cache
from hand_sim import mj,unit,BASE
from flex4 import FlexFour,thumb_curl
from pair_hand import closure

class ThumbObserver:
    def __init__(self):
        self.neutral=-.21
        self.lift_neutral=20.
    def axes(self,p):
        p=np.asarray(p)
        if p.shape!=(21,3) or not np.isfinite(p).all():raise ValueError('landmarks')
        w=p-p[0];z=unit(w[9]);xx=unit(np.cross(z,w[5]));y=unit(np.cross(z,xx));normal=xx*self.side_sign
        u=unit(p[2]-p[1])
        return p,z,y,normal,u
    def lift_value(self,p):
        p,z,y,x,u=self.axes(p)
        # Positive means moving the proximal shaft along palm +Z toward the
        # knuckles, never screen-up, irrespective of camera orientation.
        return float(np.degrees(np.arctan2(u@z,np.hypot(u@x,u@y))))
    def forensic(self,p):
        p,z,y,x,u=self.axes(p)
        v=p[4]-p[0]
        return np.array([v@x,v@z])*1000
    def inward_value(self,p):
        p=np.asarray(p)
        if p.shape!=(21,3) or not np.isfinite(p).all():raise ValueError('landmarks')
        w=p-p[0];z=unit(w[9]);x=unit(np.cross(z,w[5]));y=unit(np.cross(z,x))
        # Y faces the thumb side, with chirality-compensated palm-normal X.
        side_sign=getattr(self,'side_sign',1)
        # x = z cross index and the signed side makes moving across the palm
        # independent of flipping the entire hand in the camera image.
        normal=x*side_sign
        # Measure proximal shaft (CMC->MCP) only. Rotating distal segments about
        # MCP or IP leaves this signal unchanged.
        a=unit(p[2]-p[1])
        az=float(np.hypot(a@y,a@normal))
        if az<.15:raise ValueError('thumb azimuth unobservable near pole')
        return float((-.83*(a@y)-.56*(a@normal))/az)
    def calibrate(self,p):
        self.neutral=self.inward_value(p)
        self.lift_neutral=self.lift_value(p)
    def read(self,p,kind='bend'):
        f,b=thumb_curl(p)
        if kind=='lift':
            b=self.lift_value(p)
            f=float(np.clip((b-self.lift_neutral+3.)/40.,0.,1.))
        s=self.inward_value(p)
        inward=float(np.clip((s-self.neutral+.025)/.52,0.,1.))
        return np.array([f,inward]),np.array([b,s])

@lru_cache(maxsize=2)
def table(s):
    with np.load(BASE/'models/flexthumb_grid.npz',allow_pickle=False) as data:
        return data[s].copy()

def shell_groups(h):
    names={}
    for i in range(h.m.ngeom):
        if h.m.geom_type[i]!=mj.mjtGeom.mjGEOM_MESH or h.m.geom_dataid[i]<0:continue
        n=h.m.mesh(int(h.m.geom_dataid[i])).name
        if n in ('proximal_shell','distal_shell','finger_frame'):names[i]=n
    tipid=int(h.m.site_bodyid[h.m.site('tip4').id])
    thumb=[]
    for i,n in names.items():
        b=int(h.m.geom_bodyid[i])
        while b and b!=tipid:b=int(h.m.body_parentid[b])
        if b==tipid and n!='finger_frame':thumb.append(i)
    others=[i for i in names if i not in thumb]
    if len(thumb)!=2 or len(others)<8:raise ValueError('required collision meshes missing')
    return tuple((i,j) for i in thumb for j in others)
def clearance(h,pairs=None):
    pairs=pairs or shell_groups(h)
    return min(float(mj.mj_geomDistance(h.m,h.d,i,j,.15,None))*1000 for i,j in pairs)
def palm_size(h):
    # Declared *geometric reference* at center of the fixed robot palm.
    # The normal convention is the contact-facing -X axis of the MJCF tip site.
    tip=h.d.site('tip4')
    to_palm=np.array([0.,0.,.072])-tip.xpos
    d=np.linalg.norm(to_palm)
    n=-tip.xmat.reshape(3,3)[:,0]
    theta=float(np.degrees(np.arccos(np.clip(n@to_palm/max(d,1e-8),-1.,1.))))
    return float(d*1000),theta
class FlexThumb(FlexFour):
    def __init__(self,s):
        super().__init__(s)
        self.mesh=table(s)
        self.pairs=shell_groups(self)
        self.thumb_status='READY'
        self.thumb=ThumbObserver()
        self.thumb.side_sign=1 if s=='Right' else -1
        self.kind='bend'
        self.thumb_mix=np.zeros(2)
        self.thumb_in=None
        self.thumb_raw=None
        self.full_idx=self.adr.copy()
        q=self.cfg.q.copy();q[self.slices[3]]=self.mesh[0,0]
        self.cfg.update(q)
    def reset(self):
        super().reset()
        self.thumb_mix=np.zeros(2)
        self.thumb_in=None
        self.thumb_raw=None
        self.thumb_status='READY'
        if hasattr(self,'_old_thumb'):del self._old_thumb
        if hasattr(self,'mesh'):
            p=self.cfg.q.copy();p[self.slices[3]]=self.mesh[0,0]
            self.cfg.update(p)
    def _joint_mix(self,q0,q1,f):
        if f<=0:return q0.copy()
        if f>=1:return q1.copy()
        a=q0.copy()
        mj.mj_differentiatePos(self.m,self.qvel,1.,q0,q1)
        mj.mj_integratePos(self.m,a,self.qvel,f)
        return a
    def _thumb_pose(self,current,s):
        x,y=np.clip(s,0.,1.)*6
        i,j=min(5,int(x)),min(5,int(y))
        def point(i,j):
            q=current.copy();q[self.slices[3]]=self.mesh[i,j]
            return q
        a=self._joint_mix(point(i,j),point(i,j+1),y-j)
        b=self._joint_mix(point(i+1,j),point(i+1,j+1),y-j)
        return self._joint_mix(a,b,x-i)
    def step(self,gate,dt,points=None):
        if gate is None:return 'HOLD'
        dt=float(np.clip(dt,1/120,1/20))
        a=self.cfg.q.copy()
        prior=self.fractions.copy()
        # Update all non-thumb joint chunks using completely identical Flex4 path,
        # then substitute only thumb. Use old flex4 matched thumb as internal state
        # so it cannot influence the preceding behavior.
        if not hasattr(self,'_old_thumb'):
            self._old_thumb=self.table[0,self.slices[3]].copy()
        save=a.copy();save[self.slices[3]]=self._old_thumb
        self.cfg.update(save)
        why=super().step(gate,dt,points)
        if why!='OK':
            self.cfg.update(a)
            return why
        q=self.cfg.q.copy()
        self._old_thumb=q[self.slices[3]].copy()
        now=self.thumb_mix.copy()
        try:
            desired,raw=self.thumb.read(points,self.kind)
            self.thumb_in=desired;self.thumb_raw=raw
            now=np.clip(now+np.clip((desired-now)*(1.-np.exp(-dt*13.)),-2.05*dt,2.05*dt),0.,1.)
        except ValueError:self.thumb_raw=None
        # Reduce interpolation step if the local inverse-map ends move too fast.
        # Independent long-finger computation is preserved.
        base=q.copy();base[self.slices[3]]=a[self.slices[3]]
        # Never treat overlap as closure. The official render-only shells have
        # collision masks disabled, so explicitly measure shell distances.
        goal=now-self.thumb_mix
        back=np.maximum(self.thumb_mix-.065,0.)
        trials=[(self.thumb_mix+a*goal,'TRACKING' if a==1 else 'LIMITED') for a in (1.,.5,.25)]
        trials += [(self.thumb_mix,'HOLD'), (back,'BACK OFF')]
        for mix,status in trials:
            q2=self._thumb_pose(base,mix)
            if np.max(abs(q2[self.full_idx[6:]]-a[self.full_idx[6:]]))>3.5*dt+1e-5:continue
            motor=q2[self.full_idx[6:]]
            if np.any(motor<self.bounds[6:,0]-1e-6) or np.any(motor>self.bounds[6:,1]+1e-6):continue
            self.cfg.update(q2)
            if closure(self)>.15 or clearance(self,self.pairs)<1.0:continue
            self.thumb_mix=mix
            self.thumb_status=status
            return 'OK'
        # Do not display intersecting pose if motion cannot stay in this tested patch.
        self.cfg.update(a)
        self.fractions=prior
        self.thumb_status='COLLISION HOLD'
        return 'THUMB CLEARANCE HOLD'
