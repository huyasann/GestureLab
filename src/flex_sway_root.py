"""Separate stable-root sway from natural grip in the offline simulator."""
import numpy as np
from flex_thumb_natural import NaturalThumb,FlexThumbNatural
from flex_grip_sway import SWAY_NEUTRAL

class RootSway(NaturalThumb):
    def __init__(self,side):
        super().__init__(side)
        self.root_valid=False;self.root_conf=0.;self.sway_zero=None
    def signals(self,p):
        # Preserve the previous signed joint and approach values exactly.
        raw=super().signals(p)
        _,_,y,x,axis=self.axes(p)
        a,b=float(axis@y),float(axis@x)
        self.root_conf=float(np.hypot(a,b))
        # Root bearing has no reliable yaw when nearly along palm Z.
        self.root_valid=self.root_conf>=.26
        self.bearing_valid=self.root_valid
        raw[1]=float(np.degrees(np.arctan2(-b,a))) if self.root_valid else np.nan
        return raw
    def read(self,p,kind='grip-sway'):
        q,r=super().read(p,kind)
        return q,r
class FlexRootSway(FlexThumbNatural):
    def __init__(self,s):
        super().__init__(s)
        self.thumb=RootSway(s)
