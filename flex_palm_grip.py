"""Shift only the robot thumb GRIP output toward its anatomical palm center."""
import numpy as np
from flex_grip_arc import FlexGripArc
from flex_grip_sway import SWAY_NEUTRAL
from flexthumb import palm_size,clearance

def palm_channel(grip,sway,inner_edge_scale=1.):
    # Sweep stays independent at its input: command itself is unchanged.
    # Add grip-dependent center approach on existing validated workspace,
    # with room reserved for side control and no extrapolation.
    grip=float(np.clip(grip,0,1));sway=float(np.clip(sway,0,1))
    return sway+inner_edge_scale*.76*grip*(1.-sway)

class FlexPalmGrip(FlexGripArc):
    def _thumb_pose(self,current,s):
        g,y=np.asarray(s,dtype=float)
        return super()._thumb_pose(current,[g,palm_channel(g,y)])
    def effective_sway_mm(self):
        return palm_channel(*self.thumb_mix)*23.
