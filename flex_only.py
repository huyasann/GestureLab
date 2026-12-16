"""Flexion-only V1 alternative. Simulation only: no hardware API."""
import numpy as np
from hand_ik_v2 import Hand
from hand_sim import Filter, unit
from reach_v2 import map_target
from target_audit import synthetic
DIGITS=(5,9,13)
def magnitude(a):
    va=unit(a[1]-a[0])
    vb=unit(a[2]-a[1])
    vc=unit(a[3]-a[2])
    # Angles at adjacent finger segments. Excludes MCP Y orientation/spread.
    b=np.arccos(np.clip(va@vb,-1.,1.))
    c=np.arccos(np.clip(vb@vc,-1.,1.))
    return .60*b+.40*c
def curled(points):
    p=np.asarray(points,dtype=float)
    if p.shape!=(21,3) or not np.isfinite(p).all():raise ValueError('landmark')
    rel=p-p[0]
    _=unit(np.cross(unit(rel[9]),rel[5]))
    out=np.empty(4)
    for j,k in enumerate(DIGITS):
        # Bend from shortening the end-to-end chord plus internal joint angles.
        # No palm X/Y offset is ever used as lateral command.
        a=p[k:k+4]
        v=a[-1]-a[0]
        length=np.linalg.norm(np.diff(a,axis=0),axis=1).sum()
        if not .02<length<.16:raise ValueError('bad finger length')
        straightness=np.linalg.norm(v)/length
        bend=magnitude(a)
        # A rigid sideways rotation of one finger about its base preserves both ratios.
        cord=1-np.clip(straightness,0.,1.)
        opening=np.clip((bend-.04)/1.17,0.,1.)
        roundness=np.clip(cord/.32,0.,1.)
        # Bend magnitude is invariant to rigid sideways angling of the whole finger.
        out[j]=.66*opening+.34*roundness
    # A thumb is not a fourth long finger. Distinguish opposition/adduction using
    # relative closeness to pinky base, with hand-size normalization. Spread of
    # other fingers is never applied to the other three. This is its own arc.
    size=np.linalg.norm(rel[9])
    if not .026<size<.18:raise ValueError('palm length')
    aperture=np.linalg.norm(rel[4]-rel[17])/size
    out[3]=np.clip((1.40-aperture)/.79,0.,1.)
    return out
class FlexFilter(Filter):
    def __init__(self,side):
        super().__init__(side)
        self.offset=np.zeros(4)
        self.current=None
    def feed(self,rows,now):
        items=[r for r in rows if r['side_raw']==self.side and r['side_score']>=.8]
        if len(items)!=1:return self.missing(now)
        r=items[0]
        try:geom=curled(r['mp_world_xyz_m'])
        except ValueError:return self.missing(now)
        w=np.asarray(r['xyz_normalized'][0][:2])
        if self.last is not None and (now-self.last>.25 or np.linalg.norm(w-self.anchor)>.28):
            self.reset();self.current=None
            if self.calib is not None:self.calib=[]
        if self.calib is not None:
            if r.get('gesture')=='Open_Palm':
                self.calib.append(geom)
                if len(self.calib)>=15:
                    self.offset=np.minimum(np.median(self.calib,axis=0),.35)
                    self.calib=None
            else:self.calib=[]
        v=np.clip((geom-self.offset)/np.maximum(1-self.offset,1e-6),0,1)
        dt=1/30 if self.last is None else np.clip(now-self.last,1e-4,.10)
        self.last=now;self.anchor=w.copy();self.count+=1
        if self.prev is None:self.prev=v.copy()
        else:
            delta=v-self.prev
            a=1-np.exp(-dt*(13.+np.clip(36*np.abs(delta),0.,15.)))
            self.prev+=np.clip(delta*a,-3.5*dt,3.5*dt)
        if self.calib is not None:return None,f'OPEN PALM  {len(self.calib)}/15'
        if self.count<3:return None,'ACQUIRING'
        self.current=self.prev.copy()
        # Neutral lateral channel independent of camera estimated XYZ and handedness.
        return map_target(np.stack([self.current,np.zeros(4)],axis=1),self.side),'TRACKING'
