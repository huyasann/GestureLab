"""Simulation only. Official Pollen Robotics Enhanced MJCF, Mink differential IK.
Port of the AH-Enhanced-Demo marker convention to MediaPipe Tasks. See README."""
from pathlib import Path
import numpy as np, time
import mujoco as mj, mink
BASE=Path(__file__).resolve().parent
MJCF=BASE/'upstream/AH_Enhanced_Demo/AmazingHand_Enhanced/Demo/AHSimulation/AHSimulation'
SIDES=('Right','Left')
MOTORS=[f'finger{f}_motor{j}' for f in range(1,5) for j in (1,2)]
def unit(v):
    n=np.linalg.norm(v)
    if not np.isfinite(n) or n<.004:raise ValueError('degenerate palm')
    return v/n
def project(points,side):
    xyz=np.asarray(points,dtype=float)
    if xyz.shape!=(21,3) or not np.isfinite(xyz).all():raise ValueError('bad landmarks')
    if side not in SIDES:raise ValueError('side')
    p=xyz-xyz[0]
    z=unit(p[9])
    x=unit(np.cross(-p[5] if side=='Right' else p[5],z))
    y=np.cross(z,x)
    # Mirrored camera -> robot hand. Palm coordinates are wrist relative.
    R=np.stack([x,-y,z])
    tips=p[[8,12,16,4]]@R.T
    if np.linalg.norm(tips,axis=1).max()>.32:raise ValueError('out of scope')
    # No fixed camera-axis +4cm bias: use the same local basis for all tips.
    return tips
def targets(tips,side,bias):
    t=tips.copy()
    t[:3,0]-=bias
    t[:3,0]=np.maximum(t[:3,0],-.012)
    t[:3,0]-=.010
    t[:3,1]+=np.array([.010,-.005,-.020])*(1 if side=='Right' else -1)
    return t
class Filter:
    def __init__(self,side):
        self.side=side;self.bias=np.zeros(3);self.calib=None;self.reset()
    def reset(self):
        self.last=None;self.prev=None;self.anchor=None;self.count=0
    def calibrate(self):self.calib=[]
    def feed(self,rows,now):
        items=[a for a in rows if a['side_raw']==self.side and a['side_score']>=.8]
        if len(items)!=1:return self.missing(now)
        row=items[0]
        try:tips=project(row['mp_world_xyz_m'],self.side)
        except ValueError:return self.missing(now)
        wrist=np.asarray(row['xyz_normalized'][0][:2])
        if self.last is not None and (now-self.last>.25 or np.linalg.norm(wrist-self.anchor)>.28):
            self.reset()
            if self.calib is not None:self.calib=[]
        if self.calib is not None:
            if row.get('gesture')=='Open_Palm':
                self.calib.append(tips[:3,0].copy())
                if len(self.calib)>=15:
                    self.bias=np.median(self.calib,axis=0);self.calib=None
            else:self.calib=[]
        raw=targets(tips,self.side,self.bias)
        dt=1/30 if self.last is None else max(1e-4,min(.10,now-self.last))
        self.last=now;self.anchor=wrist.copy();self.count+=1
        if self.prev is None:self.prev=raw
        else:
            delta=raw-self.prev
            speed=np.linalg.norm(delta,axis=1,keepdims=True)/dt
            alpha=1-np.exp(-dt*(14+np.clip(speed*28,0,20)))
            self.prev+=np.clip(delta*alpha,-.55*dt,.55*dt)
        if self.calib is not None:return None,f'OPEN PALM  {len(self.calib)}/15'
        if self.count<3:return None,'ACQUIRING'
        return self.prev.copy(),'TRACKING'
    def missing(self,now):
        if self.calib is not None:self.calib=[]
        self.count=0
        if self.last is not None and now-self.last<=.25:return None,'HOLD'
        self.reset()
        return None,'NO HAND / FROZEN'
class Hand:
    def __init__(self,side):
        self.side=side
        self.m=mj.MjModel.from_xml_path(str(MJCF/f'AH_{side}'/'mjcf'/'scene.xml'))
        self.cfg=mink.Configuration(self.m)
        self.d=self.cfg.data
        self.post=mink.PostureTask(self.m,cost=.002)
        self.fingers=[mink.FrameTask(frame_name=f'tip{i}',frame_type='site',position_cost=1.,orientation_cost=0.,lm_damping=1.) for i in range(1,5)]
        self.tasks=[mink.EqualityConstraintTask(self.m,cost=1000.),self.post]+self.fingers
        self.jids=np.array([self.m.joint(n).id for n in MOTORS])
        self.bounds=self.m.jnt_range[self.jids]
        self.adr=self.m.jnt_qposadr[self.jids]
        self.dofs=self.m.jnt_dofadr[self.jids]
        self.reset()
    def reset(self):
        self.cfg.update_from_keyframe('zero')
        self.post.set_target_from_configuration(self.cfg)
        for i in range(1,5):mink.move_mocap_to_frame(self.m,self.d,f'finger{i}_target',f'tip{i}','site')
        self.cfg.update(self.cfg.q.copy())
        self.zero=self.tips()
    def tips(self):return np.array([self.d.site(f'tip{i}').xpos for i in range(1,5)])
    def joints(self):return self.d.qpos[self.adr].copy()
    def step(self,goal,dt):
        if goal is None:return 'HOLD'
        if goal.shape!=(4,3) or not np.isfinite(goal).all():return 'BAD GOAL'
        before=self.d.qpos.copy()
        try:
            for i,task in enumerate(self.fingers):
                name=f'finger{i+1}_target'
                self.d.mocap_pos[self.m.body(name).mocapid[0]]=goal[i]
                task.set_target(mink.SE3.from_mocap_name(self.m,self.d,name))
            dt=float(np.clip(dt,1/120,1/20))
            v=mink.solve_ik(self.cfg,self.tasks,dt,'quadprog',1e-5)
            v=v*min(1.,3.5/max(float(abs(v[self.dofs]).max()),1e-9))
            self.cfg.integrate_inplace(v,dt)
            q=self.joints()
            if not np.isfinite(self.d.qpos).all() or np.any(q<self.bounds[:,0]-1e-6) or np.any(q>self.bounds[:,1]+1e-6):raise ValueError('joint limit')
            return 'OK'
        except Exception as e:
            self.cfg.update(before)
            return type(e).__name__
    def renderer(self):
        self.render=mj.Renderer(self.m,height=450,width=500)
        self.cam=mj.MjvCamera()
        mj.mjv_defaultFreeCamera(self.m,self.cam)
        self.cam.distance=.32; self.cam.lookat[:]=[.01,0,.084]
        self.cam.elevation=-14;self.cam.azimuth=152 if self.side=='Right' else 208
        self.option=mj.MjvOption();self.option.geomgroup[3]=0
    def view(self):
        self.render.update_scene(self.d,camera=self.cam,scene_option=self.option)
        return self.render.render()
    def close(self):
        if hasattr(self,'render'):self.render.close()
