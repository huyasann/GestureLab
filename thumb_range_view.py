"""Official-model local thumb travel, current UI workspace (not hard motor limits)."""
import ctypes,sys,time,cv2
from ctypes import wintypes
import numpy as np
from flex_palm_grip import FlexPalmGrip,palm_channel
from flex_grip_sway import SWAY_NEUTRAL
from flexthumb import palm_size,clearance
from flex4 import track
from hand_sim import BASE,SIDES,mj
from pair_hand import angle,closure
from palm_view_align import PalmView
from target_panel import text
WIN='GestureLab  /  Thumb Range Explorer  /  NO CAMERA'
def set_pose(h,f,g,s):
    _,p=track(h.side)
    # Each fixed posture is a generated native three-finger pose.
    q=h._thumb_pose(p[round(f*48)].copy(),[g,s])
    h.cfg.update(q)
    return float(clearance(h,h.pairs)),float(closure(h))
def measure(h):
    rec=[]
    for closed in (False,True):
        for style in ['grip','sway','joint']:
            for p in np.linspace(0,1,31):
                if style=='grip':g,s=p,SWAY_NEUTRAL
                elif style=='sway':g,s=0,p
                else:g,s=p,p
                c,e=set_pose(h,float(closed),g,s)
                rec.append((closed,style,float(p),float(c),float(e),*palm_size(h),float(abs(h.tips()[3,1]*1000.)),float(angle(h))))
    return rec
def main():
    check='--check' in sys.argv
    name=WIN+(' / TEST' if check else '')
    u=ctypes.windll.user32;u.FindWindowW.restype=wintypes.HWND
    if u.FindWindowW(None,name):return 4
    cv2.namedWindow(name,cv2.WINDOW_NORMAL);cv2.resizeWindow(name,1260,680)
    canvas=np.full((680,1260,3),(28,21,18),np.uint8)
    text(canvas,'Loading verified linkages and measuring thumb range...',21,55,(154,241,165),.64)
    cv2.imshow(name,canvas);cv2.waitKey(1)
    cam=PalmView();cam.az=-14.;cam.el=6.
    cv2.setMouseCallback(name,cam.mouse)
    h={s:FlexPalmGrip(s) for s in SIDES}
    stats={}
    for s,x in h.items():
        x.renderer()
        stats[s]=measure(x)
        print(s,'sampled 186 native poses; min shell %.2fmm'%min(z[3] for z in stats[s]),flush=True)
        for cc in (False,True):
            for mode,value in [('grip',0),('grip',1),('sway',0),('sway',1),('joint',1)]:
                vv=[z for z in stats[s] if z[0]==cc and z[1]==mode and abs(z[2]-value)<1e-7][0]
                print(s, 'fist' if cc else 'open',mode,value,'clear/link/dist/face/lateral/bend:',np.round(vv[3:],2),flush=True)
    s='Right';mode='grip';closed=True;t=0.;last=time.perf_counter();freeze=False;n=0
    while cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)>=1:
        now=time.perf_counter();dt=min(.04,now-last);last=now
        if not freeze:t+=dt
        ask=(1-np.cos((t%7)*np.pi*2/7))*.5
        aperture=1. if closed else 0.
        x=h[s]
        rec=[z for z in stats[s] if z[0]==closed and z[1]==mode]
        distant=max(z[2] for z in rec if z[3]>=1. and z[4]<.15)
        applied=min(ask,distant)
        if mode=='grip':g,j=applied,SWAY_NEUTRAL
        elif mode=='sway':g,j=0.,applied
        else:g,j=applied,applied
        c,e=set_pose(x,aperture,g,j)
        # Enforce at rendered intermediates too, not just samples.
        if c<1. or e>.15:
            for a in np.linspace(applied,0,25):
                if mode=='grip':g,j=a,SWAY_NEUTRAL
                elif mode=='sway':g,j=0.,a
                else:g,j=a,a
                c,e=set_pose(x,aperture,g,j)
                if c>=1. and e<=.15:applied=float(a);break
        cam.robot_camera(x.cam)
        x.render.update_scene(x.d,camera=x.cam,scene_option=x.option)
        sc=x.render.scene
        for b in sc.geoms[:sc.ngeom]:
            if b.objtype==mj.mjtObj.mjOBJ_GEOM and b.objid>=0 and x.m.body(int(x.m.geom_bodyid[b.objid])).name.endswith('_target'):b.rgba[3]=0.
        pos=x.tips()[3]
        gm=sc.geoms[sc.ngeom]
        mj.mjv_initGeom(gm,mj.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array([.84,.93,.32,1.],dtype=np.float32))
        mj.mjv_connector(gm,mj.mjtGeom.mjGEOM_CAPSULE,.0014,pos,np.array([0.,0.,.072]))
        sc.ngeom+=1
        canvas[:]=(28,21,18)
        canvas[91:541,19:519]=cv2.cvtColor(x.render.render(),cv2.COLOR_RGB2BGR)
        text(canvas,'THUMB RANGE EXPLORER',22,37,(161,243,173),.80)
        text(canvas,s.upper()+' / '+('OTHER THREE CLOSED' if closed else 'OTHER THREE OPEN')+' / '+mode.upper()+(' / PAUSED' if freeze else ''),22,65,(196,222,204),.52)
        status='POLY LIMIT' if applied<ask-.001 else 'TRACKING'
        text(canvas,f'REQUESTED {100*ask:5.1f}%   ACTUALLY SHOWN {100*applied:5.1f}%   {status}',544,134,(211,243,205),.61)
        text(canvas,'Chosen calibrated workspace 0-100%, not a measured hard limit.',544,168,(173,185,172),.48)
        cv2.rectangle(canvas,(544,194),(1208,208),(64,55,46),-1)
        cv2.rectangle(canvas,(544,194),(544+round(664*applied),208),(144,235,145),-1)
        dst,fa=palm_size(x)
        text(canvas,f'THUMB BEND          {angle(x):6.1f} deg',544,268,(207,225,208),.64)
        text(canvas,f'DISTANCE TO PALM   {dst:6.1f} mm',544,312,(207,225,208),.64)
        text(canvas,f'SIDE OFFSET |Y|   {abs(pos[1]*1000):6.1f} mm',544,356,(207,225,208),.64)
        text(canvas,f'SHELL CLEARANCE    {c:6.1f} mm  (min allowed 1.0)',544,400,(195,231,165),.61)
        text(canvas,f'CHECKED ENDPOINT   {distant*100:6.1f}% of current map',544,444,(210,219,160),.58)
        text(canvas,'Purple/red marker is not a pass. The line links the thumb tip to the fixed palm reference.',22,582,(190,207,192),.49)
        text(canvas,'1 pure grip    2 pure side sway (0 outward, 100 inward)    3 both    T toggle open/fist    R/L side',22,617,(189,231,195),.55)
        text(canvas,'Drag/zoom view   Space pause   Q exit. Never opens a camera. Does not move hardware.',22,651,(169,196,178),.50)
        cv2.imshow(name,canvas);key=cv2.waitKey(1)&255
        if key==27 or key==ord('q'):break
        if key in (49,50,51):mode=['grip','sway','joint'][key-49];t=0
        if key in (ord('r'),ord('l')):s='Right' if key==ord('r') else 'Left';t=0
        if key==ord('t'):closed=not closed;t=0
        if key==ord(' '):freeze=not freeze
        n+=1
        if n%30==0 and not check:
            (BASE/'results/thumb_range_status.txt').write_text(f'{time.strftime("%H:%M:%S")} visible=1 camera=false side={s} closed={closed} mode={mode} request={ask:.3f} applied={applied:.3f} clearance_mm={c:.2f}',encoding='utf-8')
        if check and n==45:break
    for x in h.values():x.close()
    cv2.destroyAllWindows()
if __name__=='__main__':sys.exit(main())
