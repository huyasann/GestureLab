"""Optional two-end human thumb SWAY calibration. Model path and limits unchanged."""
import numpy as np
from flex_palm_grip import FlexPalmGrip
from flex_grip_arc import GripArcObserver
from flex_grip_sway import SWAY_NEUTRAL

class ThumbCal(GripArcObserver):
    def __init__(self,side):
        super().__init__(side)
        self.ends=[None,None]
        self.calibration='default'
        self.angles=None
    def calibrate(self,p):
        super().calibrate(p)
        self.ends=[None,None]
        self.angles=None
        self.calibration='neutral set / capture both ends'
    def record_end(self,p,inside):
        raw=self.signals(p)
        if not self.bearing_valid or self.sway_zero is None:
            self.calibration='center first; visible thumb required'
            return False
        ax=(raw[1]-self.sway_zero+180.)%360.-180.
        ax*=self.sign
        if inside and ax<5. or not inside and ax>-5.:
            self.calibration='wrong side or too little travel (need 5 deg)'
            return False
        self.ends[1 if inside else 0]=float(ax)
        self.calibration='two ends set' if all(n is not None for n in self.ends) else 'one edge set'
        return True
    def read(self,p,kind='grip-sway'):
        cmd,raw=super().read(p,kind)
        sw=raw[1]
        dead=.9
        caps=self.ends[1] if sw>=0 else -self.ends[0] if self.ends[0] is not None else None
        if caps is None:
            # Usable when camera sees only a small range. An explicit endpoint
            # always overrides this and avoids saturating earlier for large hands.
            caps=23.
        scaled=float(np.clip((abs(sw)-dead)/max(caps-dead,4.),0.,1.))
        q=SWAY_NEUTRAL+scaled*((1.-SWAY_NEUTRAL) if sw>=0 else -SWAY_NEUTRAL)
        self.angles=(float(sw),float(caps))
        self.limited=(self.limited[0],abs(sw)>caps)
        return np.array([cmd[0],q]),raw

class FlexThumbCal(FlexPalmGrip):
    def __init__(self,side):
        super().__init__(side)
        self.thumb=ThumbCal(side)
