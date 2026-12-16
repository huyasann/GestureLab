"""Two-dimensional thumb gesture input and verified model-space output (simulation only)."""
import numpy as np
from hand_sim import BASE,unit
from flexthumb import FlexThumb,ThumbObserver,clearance,palm_size
from flexdistal import DistalObserver
from functools import lru_cache

SWAY_NEUTRAL=(62.-55.)/23.
@lru_cache(maxsize=2)
def grids(side):
    with np.load(BASE/'models/thumb_grip_sway.npz',allow_pickle=False) as z:return z[side].copy()

class GripSwayObserver(ThumbObserver):
    def __init__(self,s):
        super().__init__()
        self.side_sign=1 if s=='Right' else -1
        self.zero=None;self.sign=1.;self.grip_sign=1.;self.info=None;self.limited=(False,False)
    def signals(self,p):
        p,z,y,x,u=self.axes(p)
        vectors=np.diff(p[1:5],axis=0)
        lengths=np.linalg.norm(vectors,axis=1)
        if min(lengths)<.006:raise ValueError('degenerate thumb')
        segments=vectors/lengths[:,None]
        # Continual signed meridional flexion of the two far links relative to
        # CMC->MCP instead of their absolute pointing; yaw alone preserves it.
        el=np.degrees(np.arcsin(np.clip(segments@z,-1.,1.)))
        val=.62*(el[1]-el[0])+.38*(el[2]-el[0])
        palm_center=(p[0]+p[9])*.5
        palm_scale=np.linalg.norm(p[9]-p[0])
        virtual_tip=p[2]+u*sum(lengths[1:])
        contact=float((np.linalg.norm(virtual_tip-palm_center)-np.linalg.norm(p[4]-palm_center))/palm_scale)
        # Bearing measured in the palm cross-plane; flexion only changes the
        # vertical component, which drops out. Combine base and distal angle
        # rather than final tip position. Both an entire-thumb sway and distal
        # swivel are detectable without using the flexion angle for sway.
        az=np.arctan2(-(segments@x),segments@y)
        power=np.hypot(segments@x,segments@y)
        weights=np.array([.44,.30,.26])*np.clip((power-.14)/.36,0,1)
        if weights.sum()<.10:raise ValueError('yaw hidden near palm-axis pole')
        yaw=float(np.degrees(np.arctan2(weights@np.sin(az),weights@np.cos(az))))
        return np.array([val,yaw,contact])
    def calibrate(self,p):
        self.zero=self.signals(p)
    def read(self,p,kind='grip-sway'):
        raw=self.signals(p)
        if self.zero is None:self.zero=raw.copy()
        g,az,dc=raw-self.zero
        g*=self.grip_sign
        az=((az+180.)%360.-180.)*self.sign
        # The contact metric is evidence for interpreting motion, not an
        # extra independent driving channel. Non-approaching extreme curl
        # is attenuated, never hijacks the sway channel.
        if dc<-.075:g*=float(np.clip(1.+(dc+.075)*3.,.55,1.))
        pct=(g-3.)/43.
        sw=az/34.
        self.limited=(pct>1.,abs(sw)>1.)
        pct=float(np.clip(pct,0.,1.));sw=float(np.clip(sw,-1.,1.))
        val=SWAY_NEUTRAL+sw*((1.-SWAY_NEUTRAL) if sw>=0 else SWAY_NEUTRAL)
        self.info=np.array([g,az,dc])
        return np.array([pct,val]),self.info

class FlexGripSway(FlexThumb):
    def __init__(self,s):
        super().__init__(s)
        self.mesh=grids(s)
        four=GripSwayObserver(s)
        self.thumb=four
        self.distal=DistalObserver(s)
        self.kind='grip-sway'
        self.thumb_mix=np.array([0.,SWAY_NEUTRAL])
        self.cfg.update(self._thumb_pose(self.cfg.q.copy(),self.thumb_mix))
    def reset(self):
        super().reset()
        if hasattr(self,'distal'):
            self.thumb_mix=np.array([0.,SWAY_NEUTRAL])
            self.cfg.update(self._thumb_pose(self.cfg.q.copy(),self.thumb_mix))
    def sway(self):
        y=self.thumb_mix[1]
        return (y-SWAY_NEUTRAL)/((1.-SWAY_NEUTRAL) if y>=SWAY_NEUTRAL else SWAY_NEUTRAL)
