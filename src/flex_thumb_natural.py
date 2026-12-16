"""Thumb grip adds base-driven approach independent of long finger posture."""
import numpy as np
from flex_thumb_cal import ThumbCal,FlexThumbCal
from flex_grip_sway import SWAY_NEUTRAL
from hand_sim import unit

class NaturalThumb(ThumbCal):
    def __init__(self,side):
        super().__init__(side)
        self.reach_zero=None; self.reach_drive=0.; self.joint_drive=0.
        self.reach_input=0.;self.approach_valid=False
    def reach_features(self,p):
        p,z,y,n,u=self.axes(p)
        scale=np.linalg.norm(p[9]-p[0])
        if not .032<scale<.155:raise ValueError('palm reference scale')
        root=(p[1]-p[0])/scale
        # Point inside the physical palm, referenced to midpoint of palm
        # rather than index *tips*, so curling other fingers does not change it.
        center=(p[9]-p[0])*.61/scale
        tip=p[4]
        mcp=p[2]
        # Remove azimuth-only rotation by converting x/y to radial length about
        # palm Z. A sideways sweep of a shaft around its own base then leaves
        # altitude and radial shaft projection unchanged.
        a=(tip-p[1])/scale
        b=(mcp-p[1])/scale
        def rz(v):
            h=v@z
            return np.hypot(v@y,v@n),h
        ra,za=rz(a); rb,zb=rz(b)
        v=np.array([root@n,root@y,root@z,ra,za,rb,zb])
        d=np.linalg.norm(tip-(p[0]+center*scale))/scale
        return v,float(d)
    def calibrate(self,p):
        super().calibrate(p)
        v,d=self.reach_features(p)
        self.reach_zero=(v.copy(),float(d))
    def read(self,p,kind='grip-sway'):
        old,raw=super().read(p,kind)
        self.joint_drive=float(old[0])
        v,d=self.reach_features(p)
        if self.reach_zero is None:self.reach_zero=(v.copy(),float(d))
        neutral,dist=self.reach_zero
        dz=neutral-v
        approaching=dist-d
        # Distance evidence gates the added branch; neither straight movement
        # away from the palm nor a whole-hand camera translation qualifies.
        sideways=max(0.,float(dz[1])-.40*abs(float(dz[0])))
        shortening=max(0.,float(dz[3]))
        shaft=max(0.,float(v[6]-neutral[6]))
        # Keep sideways-only distal motion from firing: it leaves shaft pitch
        # and its radial length alone. Contact is evidence, not a 3rd motor.
        pitch=shaft if v[4]>=neutral[4]-.04 else 0.
        motion=max(sideways,shortening,.76*pitch)
        reach=motion*np.clip((approaching-.027)/.085,0.,1.)
        self.reach_input=float(approaching)
        self.reach_drive=float(np.clip((reach-.025)/.24,0.,1.))
        self.approach_valid=bool(approaching>.027)
        old[0]=max(self.joint_drive,self.reach_drive)
        return old,raw

class FlexThumbNatural(FlexThumbCal):
    def __init__(self,side):
        super().__init__(side)
        self.thumb=NaturalThumb(side)
