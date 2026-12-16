"""Experimental index-only closed-chain path; no hardware."""
from hand_sim import Hand, Filter, np, unit, mj, mink, BASE
from pair_hand import PairHand, motor_targets, closure
from functools import lru_cache
def index_curl(points):
    p=np.asarray(points,dtype=float)
    if p.shape!=(21,3) or not np.isfinite(p).all():raise ValueError('bad index landmarks')
    palm_z=unit(p[9]-p[0])
    palm_x=unit(np.cross(palm_z,p[5]-p[0]))
    # Extract flexion in the palm-normal plane, explicitly discard finger sideways
    # component. Subtract adjacent segment angles, not any tip XYZ.
    link=np.diff(p[5:9],axis=0)
    u=link@palm_z;v=link@palm_x
    if np.min(np.hypot(u,v))<.006:raise ValueError('foreshortened index')
    a=np.unwrap(np.arctan2(v,u))
    bend=.70*abs(a[1]-a[0])+.30*abs(a[2]-a[1])
    deg=float(np.degrees(bend))
    # Soft 5-degree small-bend gate, saturates around a coherent 60-degree PIP/DIP mix.
    return float(np.clip((deg-5.)/55.,0.,1.)),deg
@lru_cache(maxsize=2)
def curve(side):
    builder=PairHand(side)
    idx0=int(builder.m.jnt_qposadr[builder.jids[0]])
    stop=int(builder.m.jnt_qposadr[builder.jids[2]])
    idx=slice(idx0,stop)
    only=builder.m.jnt_qposadr[builder.jids[:2]]
    q=builder.cfg.q.copy();path=[];tips=[]
    # Generate once locally with associated joints, including passive linkages,
    # instead of injecting individual unclosed motor angles.
    for f in np.linspace(0,1,49):
        target=np.degrees(builder.joints())
        target[:2]=motor_targets(side,np.full(4,f))[:2]
        for _ in range(8):
            r=builder.drive(target,1/30)
            if r!='OK':raise RuntimeError(r)
        if closure(builder)>.05:raise RuntimeError('index calibration closure failed')
        path.append(builder.cfg.q[idx].copy())
        tips.append(builder.tips()[0].copy())
    for j in range(builder.m.neq):
        aa=int(builder.m.site_bodyid[int(builder.m.eq_obj1id[j])])
        bb=int(builder.m.site_bodyid[int(builder.m.eq_obj2id[j])])
        def root(body):
            motor_bodies={int(builder.m.jnt_bodyid[n]) for n in builder.jids[:2]}
            while body:
                if body in motor_bodies:return True
                body=int(builder.m.body_parentid[body])
            return False
        wrist=int(builder.m.body_parentid[int(builder.m.jnt_bodyid[builder.jids[0]])])
        if root(aa)!=root(bb) and aa!=wrist and bb!=wrist:raise RuntimeError(f'unexpected shared moving linkage {j}: {aa}, {bb}')
    builder.close()
    return idx,np.array(path),np.array(tips)
class IndexHand(Hand):
    def __init__(self,side):
        super().__init__(side)
        self.idx,self.path,self.pathtips=curve(side)
        self.fraction=0.;self.angle_deg=None
        self.rate=.0;self.tag='OLD'
        self.ref=Hand(side)
    def reset(self):
        super().reset()
        self.fraction=0.;self.angle_deg=None;self.tag='OLD'
        if hasattr(self,'ref'):self.ref.reset()
    def step(self,goal,dt,observed=None):
        if goal is None:return 'HOLD'
        if observed is None:return 'NO LANDMARKS'
        try:f,deg=index_curl(observed)
        except ValueError:
            # Keep index at last reachable setpoint; continue old logic on other fingers.
            f=self.fraction;deg=None
        self.angle_deg=deg
        old=self.ref.d.qpos.copy()
        why=self.ref.step(goal,dt)
        if why!='OK':return why
        elapsed=float(np.clip(dt,1/120,1/20))
        delta=f-self.fraction
        alpha=1.-np.exp(-elapsed*14.)
        s=float(np.clip(self.fraction+np.clip(delta*alpha,-2.40*elapsed,2.40*elapsed),0,1))
        i=min(47,int(s*48));h=s*48-i
        q=self.ref.d.qpos.copy()
        vel=np.empty(self.m.nv)
        q0=q.copy();q0[self.idx]=self.path[i]
        q1=q.copy();q1[self.idx]=self.path[i+1]
        mj.mj_differentiatePos(self.m,vel,1.0,q0,q1)
        mj.mj_integratePos(self.m,q0,vel,h)
        jump=float(np.max(abs(q0[self.adr[:2]]-self.d.qpos[self.adr[:2]])))
        if self.tag=='TRIAL' and jump>3.5*elapsed+1e-5:
            self.ref.cfg.update(old)
            return 'INDEX RATE'
        self.cfg.update(q0)
        # mocap drawing remains original for the other three. Index target is a
        # reachable path demonstration; no fake raw XYZ path is fed to any motor.
        self.d.mocap_pos[:]=self.ref.d.mocap_pos
        self.d.mocap_pos[self.m.body('finger1_target').mocapid[0]]=self.tips()[0]
        self.fraction=s
        self.tag='TRIAL'
        assert np.allclose(self.joints()[2:],self.ref.joints()[2:],atol=1e-6)
        return 'OK'
    def draw_targets(self,old):
        v=old.copy()
        v[0]=self.tips()[0]
        return v
    def close(self):
        self.ref.close();super().close()
