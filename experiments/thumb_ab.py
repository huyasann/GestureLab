"""Thumb A/B on fixed synthetic motion. No camera."""
import ctypes,time,cv2,numpy as np,sys
from ctypes import wintypes
from flexthumb import FlexThumb,palm_size,clearance,BASE,mj
from flex4 import FlexFour
from pair_hand import angle
from target_audit import synthetic
from test_thumb_lift import sample
from target_orbit import View
from target_panel import text
WIN='GestureLab  /  Thumb Toward Palm A-B  /  NO CAMERA'
def natural(side,v):
    p=synthetic(side,v)['mp_world_xyz_m'].copy()
    yaw=v*.6*np.pi/180*(1 if side=='Left' else -1)
    Q=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1.]])
    p[2:5]=(p[2:5]-p[1])@Q+p[1]
    h=-1 if side=='Right' else 1
    p[3]+= np.sin(v*np.pi/180)*np.array([0.,h*.010,-.009])
    p[4]+= np.sin(v*np.pi/180)*np.array([.027,h*.016,-.015])
    return p
def draw(h,asp,label,out,c):
    h.cam.azimuth=asp.az+180;h.cam.elevation=-asp.el;h.cam.distance=.34/asp.zoom
    h.render.update_scene(h.d,camera=h.cam,scene_option=h.option)
    sc=h.render.scene
    for g in sc.geoms[:sc.ngeom]:
        if g.objtype==mj.mjtObj.mjOBJ_GEOM and g.objid>=0 and h.m.body(int(h.m.geom_bodyid[g.objid])).name.endswith('_target'):g.rgba[3]=0.
    p=h.d.site('tip4')
    n=-p.xmat.reshape(3,3)[:,0]
    palm=np.array([0.,0.,.072])
    for aa,bb,w,col in [(p.xpos,palm,.0009,[.93,.77,.30,.9]),(p.xpos,p.xpos+.045*n,.0022,[.24,.96,.43,1.])]:
        g=sc.geoms[sc.ngeom]
        mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array(col,np.float32))
        mj.mjv_connector(g,mj.mjtGeom.mjGEOM_CAPSULE,w,aa,bb);sc.ngeom+=1
    out[:]=cv2.cvtColor(h.render.render(),cv2.COLOR_RGB2BGR)
    text(out,label,17,32,c,.63)
def main():
    u=ctypes.windll.user32;u.FindWindowW.restype=wintypes.HWND
    demo='--check' in sys.argv;win=WIN+(' / TEST' if demo else '')
    if u.FindWindowW(None,win):return 4
    cv2.namedWindow(win,cv2.WINDOW_NORMAL);cv2.resizeWindow(win,1100,692)
    canvas=np.full((692,1100,3),(29,20,17),np.uint8)
    cv2.imshow(win,canvas);cv2.waitKey(1)
    view=View();view.az=-38.;view.el=15.
    cv2.setMouseCallback(win,view.mouse)
    s={k:(FlexFour(k),FlexThumb(k)) for k in ['Left','Right']}
    for a in s.values():
        for h in a:h.renderer()
    side='Right';counter=0;pause=False;phase=0.;last=time.perf_counter();stage='fist'
    while cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)>=1:
        now=time.perf_counter();dt=float(np.clip(now-last,1/120,1/20));last=now
        if not pause:phase+=dt
        a=45*(1-np.cos(phase*2*np.pi/7))
        old,new=s[side]
        if stage=='fist':
            new.kind='bend';p=natural(side,a)
        else:
            new.kind='lift'; new.thumb.calibrate(sample(side,15.,0.))
            p=sample(side,15.+(a/90.*40. if stage=='up' else 0.),(a/90.*65. if stage=='in' else 0.))
        xx=old.step(True,dt,p);yy=new.step(True,dt,p)
        assert xx=='OK' and yy=='OK',(xx,yy)
        assert np.max(abs(old.joints()[:6]-new.joints()[:6]))<1e-7
        canvas[:]=(29,20,17)
        draw(old,view,'BEFORE / THUMB BEND ONLY',canvas[73:523,22:522],(163,219,240))
        draw(new,view,'AFTER / THUMB BEND + INWARD',canvas[73:523,572:1072],(140,241,165))
        text(canvas,'SYNTHETIC '+stage.upper()+'  /  THUMB MOVES TOWARD OWN PALM',21,35,(147,244,168),.69)
        text(canvas,side.upper()+'  /  Yellow: toward palm-center reference. Green: thumb-pad direction proxy.',21,60,(191,217,196),.48)
        for side_data,h,x in [('Old',old,22),('New',new,572)]:
            mm,deg=palm_size(h)
            text(canvas,f'{mm:.1f} mm to palm center   /   pad faces {deg:.1f} deg away',x,555,(205,224,215),.54)
            text(canvas,f'Geometry clearance = {clearance(h):+.1f} mm; thumb bend {angle(h):.1f} deg',x,589,(176,215,199),.49)
        text(canvas,f'New channels: {new.kind.upper()} {new.thumb_mix[0]*100:.0f}%     INWARD {new.thumb_mix[1]*100:.0f}%     {new.thumb_status}',22,632,(148,237,166),.55)
        text(canvas,'1 fist   2 elevation only   3 inward only   R/L side   drag   wheel   Space pause   Q quit',22,671,(176,200,183),.48)
        cv2.imshow(win,canvas)
        key=cv2.waitKey(1)&255
        if key in (ord('q'),27):break
        if key==ord(' '):pause=not pause
        if key in (49,50,51):stage=['fist','up','in'][key-49];phase=0.
        if key in (ord('r'),ord('l')):side='Right' if key==ord('r') else 'Left'
        counter+=1
        if counter%30==0 and not demo:
            (BASE/'results/thumb_ab_status.txt').write_text(f'{time.strftime("%H:%M:%S")} visible=1 no_camera=true {side} frames={counter} old={palm_size(old)} new={palm_size(new)} clearance={clearance(new):.2f}',encoding='utf-8')
        if demo and counter>=90:break
    for couple in s.values():
        for h in couple:h.close()
    cv2.destroyAllWindows()
if __name__=='__main__':sys.exit(main())
