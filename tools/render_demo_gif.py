"""Render an original GIF using the pinned Pollen Robotics model and tested curves."""
import cv2,numpy as np
from PIL import Image
from hand_sim import BASE,mj,unit
from flex_sway_root import FlexRootSway
from flexthumb import clearance
from pair_hand import closure
from test_grip_sway import sample
from target_panel import text
def load_input(side,t):
 p=sample(side,float(52*t),float(7*t),float(99*t))
 return p
def render():
 h=FlexRootSway('Right')
 h.renderer()
 h.render.close()
 h.render=mj.Renderer(h.m,height=390,width=590)
 h.cam.azimuth=151;h.cam.elevation=-15
 h.cam.distance=.295
 h.cam.lookat[:]=[.015,.010,.096]
 h.thumb.calibrate(load_input('Right',0.))
 src=np.concatenate((np.zeros(16),.5-.5*np.cos(np.linspace(0,np.pi,34)),np.ones(15),.5+.5*np.cos(np.linspace(0,np.pi,31)),np.zeros(12)))
 pictures=[];minimum=1e3;closure_error=0.
 for n,a in enumerate(src):
    p=load_input('Right',a)
    for _ in range(2):
        why=h.step(True,1/30,p)
        assert why=='OK',why
        minimum=min(minimum,clearance(h,h.pairs))
        closure_error=max(closure_error,closure(h))
    h.render.update_scene(h.d,camera=h.cam,scene_option=h.option)
    for g in h.render.scene.geoms[:h.render.scene.ngeom]:
        if g.objtype==mj.mjtObj.mjOBJ_GEOM and g.objid>=0 and h.m.body(int(h.m.geom_bodyid[g.objid])).name.endswith('_target'):
            g.rgba[3]=0.
    frame=np.full((490,650,3),(24,20,17),np.uint8)
    frame[61:451,30:620]=cv2.cvtColor(h.render.render(),cv2.COLOR_RGB2BGR)
    text(frame,'GestureLab  /  AmazingHand Enhanced',25,31,(156,241,173),.78)
    text(frame,'MUJOCO SIMULATION ONLY  /  NO CAMERA OR HARDWARE',26,53,(178,207,189),.47)
    text(frame,'OPEN  >  CLOSE  >  OPEN   |   Pollen Robotics (CC BY 4.0)',25,476,(203,224,213),.51)
    pictures.append(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).quantize(colors=128))
 h.close()
 out=BASE/'media'/'thumb-grasp-sim.gif'
 out.parent.mkdir(parents=True,exist_ok=True)
 pictures[0].save(out,save_all=True,append_images=pictures[1:],duration=67,loop=0,optimize=True)
 with Image.open(out) as f:assert f.is_animated and f.n_frames>48
 print(f'Generated animated GIF ({out.stat().st_size} bytes); tested min shell {minimum:.2f} mm, max closure {closure_error:.5f} mm.',flush=True)
if __name__=='__main__':render()
