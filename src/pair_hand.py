"""Paired-motor flexion candidate; locally tested closed-chain simulation only."""
import numpy as np
from hand_sim import Hand, SIDES, mj, mink
from math import acos,degrees

def angle(h):
    # Geometric bend of the two modeled thumb link vectors, not a human joint angle.
    terminal=int(h.m.site_bodyid[h.m.site('tip4').id])
    elbow=int(h.m.body_parentid[terminal]); base=int(h.m.body_parentid[elbow])
    a=h.d.xpos[elbow]-h.d.xpos[base]
    b=h.d.site('tip4').xpos-h.d.xpos[elbow]
    return degrees(acos(float(np.clip(a@b/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1))))

def closure(h):
    mj.mj_forward(h.m,h.d)
    typ=h.d.efc_type[:h.d.nefc]
    e=h.d.efc_pos[:h.d.nefc][typ==mj.mjtConstraint.mjCNSTR_EQUALITY]
    if len(e)==0:raise ValueError('missing closure')
    return float(np.max(np.abs(e)))*1000

# The independent common-mode motor trims define neutral lateral lanes for each
# digit near extension. Modulate only the opposed component for curl.
NEUTRAL={'Right':[-.2,1.75,4.75],'Left':[-.2,-1.10,-2.30]}
THUMB={'Right':[[-29,-7],[42,24]],'Left':[[9,28],[-19,-42]]}
def motor_targets(side,f):
    c=np.asarray(NEUTRAL[side])
    travel=-20.5+75.0*np.asarray(f[:3])
    t=np.asarray(THUMB[side])
    a=f[3]
    return np.concatenate([np.column_stack((c+travel,c-travel)).ravel(),t[0]*(1-a)+t[1]*a])
class PairHand(Hand):
    def __init__(self,s):
        super().__init__(s)
        self.motor=mink.PostureTask(self.m,cost=0.)
        costs=np.zeros(self.m.nv)
        costs[self.dofs]=1.
        self.motor.set_cost(costs)
        self.equal=mink.EqualityConstraintTask(self.m,cost=1000.)
    def drive(self,joints_deg,dt):
        q=np.deg2rad(joints_deg)
        if q.shape!=(8,) or not np.isfinite(q).all():return 'BAD GOAL'
        if np.any(q<self.bounds[:,0]) or np.any(q>self.bounds[:,1]):return 'MOTOR TARGET RANGE'
        prev=self.d.qpos.copy()
        target=prev.copy()
        target[self.adr]=q
        self.motor.set_target(target)
        dt=float(np.clip(dt,1/120,1/20))
        try:
            d=mink.solve_ik(self.cfg,[self.equal,self.motor],dt,'quadprog',1e-5)
            d*=min(1.,3.5/max(float(np.abs(d[self.dofs]).max()),1e-9))
            # Integrate then project a few times toward the nonlinear closure manifold.
            self.cfg.integrate_inplace(d,dt)
            for _ in range(7):
                if closure(self)<.01:break
                dv=mink.solve_ik(self.cfg,[self.equal],dt,'quadprog',1e-3)
                self.cfg.integrate_inplace(dv,dt)
            q2=self.joints()
            if not np.isfinite(self.d.qpos).all() or np.any(q2<self.bounds[:,0]-1e-6) or np.any(q2>self.bounds[:,1]+1e-6):raise ValueError('limit')
            e=closure(self)
            if e>.20:raise ValueError('closure %.4f mm'%e)
            return 'OK'
        except Exception as e:
            self.cfg.update(prev)
            return type(e).__name__+':'+str(e)
