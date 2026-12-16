"""Grip-v2: true signed flexion, same model grid and independent original sway."""
import numpy as np
from flex_grip_sway import FlexGripSway, GripSwayObserver, SWAY_NEUTRAL
class GripArcObserver(GripSwayObserver):
    def __init__(self,s):
        super().__init__(s)
        self.sway_zero=None
        self.last_sway=0.
        self.bearing_valid=True
    def signals(self,p):
        p,z,y,x,u=self.axes(p)
        vec=np.diff(p[1:5],axis=0)
        lengths=np.linalg.norm(vec,axis=1)
        if min(lengths)<.006:raise ValueError('degenerate thumb')
        seg=vec/lengths[:,None]
        # Freeze only at a truly ambiguous bend direction (proximal shaft
        # very nearly along the anatomical palm Z). Genuine grip is measured
        # using the signed joint-vector angle, not arcsin of a global segment.
        tp=z-(u@z)*u
        tn=np.linalg.norm(tp)
        if tn<.14:raise ValueError('true grip plane not observable')
        v=tp/tn
        # Adjacent-joint tests. A bent link projects beyond the pole with a
        # negative cosine but positive sine, giving a true >90deg angle.
        # Using separate joints avoids double-bend getting wrapped across pi.
        a0=np.arctan2(seg[1]@v,seg[1]@u)
        flex_tan=-np.sin(a0)*u+np.cos(a0)*v
        a1=np.arctan2(seg[2]@flex_tan,seg[2]@seg[1])
        if seg[1]@u<-.97 and abs(seg[1]@v)<.07 and seg[2]@u<-.92:
            # At near antiparallel the sign of signed zero is numerical noise.
            # Two links reversing toward the base establish deep closure.
            a0=abs(a0)
        # Big side swivel alone is not counted as flexion: near-zero
        # signed component in flex plane returns zero, not 180deg.
        if abs(seg[1]@v)<.02 and seg[1]@u>0.:a0=0.
        if abs(seg[2]@flex_tan)<.02 and seg[2]@seg[1]>0.:a1=0.
        grip=float(np.degrees(a0+.38*a1))
        center=(p[9]+p[0])*.5
        scale=np.linalg.norm(p[9]-p[0])
        reach=p[2]+u*sum(lengths[1:])
        approach=float((np.linalg.norm(reach-center)-np.linalg.norm(p[4]-center))/scale)
        # Original separate azimuth signal, not a 3rd motor axis. At pole
        # keep its last value. When distal flex goes behind the pole, its
        # *negative* horizontal projection does not mean a 180-degree sway.
        # Exclude those segments only for yaw, renormalizing the old weights.
        az=np.arctan2(-(seg@x),seg@y)
        power=np.hypot(seg@x,seg@y)
        w=np.array([.44,.30,.26])*np.clip((power-.14)/.36,0,1)
        primary=u-(u@z)*z
        lateral=np.dot(seg,primary)
        w*=lateral>-.035
        self.bearing_valid=w.sum()>.10
        yaw=float(np.degrees(np.arctan2(w@np.sin(az),w@np.cos(az)))) if self.bearing_valid else np.nan
        return np.array([grip,yaw,approach])
    def calibrate(self,p):
        raw=self.signals(p)
        self.zero=raw.copy()
        self.sway_zero=float(raw[1]) if self.bearing_valid else None
        self.last_sway=0.
    def read(self,p,kind='grip-sway'):
        raw=self.signals(p)
        if self.zero is None:self.zero=raw.copy()
        if self.sway_zero is None and self.bearing_valid:self.sway_zero=float(raw[1])
        g,_,dc=raw-self.zero
        g*=self.grip_sign
        if self.bearing_valid and self.sway_zero is not None:
            az=((raw[1]-self.sway_zero+180.)%360.-180.)*self.sign
            self.last_sway=az
        else:
            az=self.last_sway
        if dc<-.075:g*=float(np.clip(1.+(dc+.075)*3.,.55,1.))
        pct=(g-3.)/43.;sw=az/34.
        self.limited=(pct>1.,abs(sw)>1.)
        pct=float(np.clip(pct,0.,1.));sw=float(np.clip(sw,-1.,1.))
        y=SWAY_NEUTRAL+sw*((1.-SWAY_NEUTRAL) if sw>=0 else SWAY_NEUTRAL)
        self.info=np.array([g,az,dc])
        return np.array([pct,y]),self.info

class FlexGripArc(FlexGripSway):
    def __init__(self,s):
        super().__init__(s)
        self.thumb=GripArcObserver(s)
