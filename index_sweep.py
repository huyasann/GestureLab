"""Visible, independent review of the same index curve, no capture / hardware."""
import sys,time,ctypes,numpy as np,cv2
from ctypes import wintypes
from index_only import IndexHand,BASE,mj
from pair_hand import PairHand,closure,angle
from target_orbit import View
from target_panel import text
WIN='GestureLab  /  Index Zero and Travel  /  NO CAMERA'
def measure(h):
    tip=h.m.site('tip1').id
    d=int(h.m.site_bodyid[tip]);p=int(h.m.body_parentid[d]);b=int(h.m.body_parentid[p])
    a=h.d.xpos[p]-h.d.xpos[b]
    v=h.d.site('tip1').xpos-h.d.xpos[p]
    deg=np.degrees(np.arccos(np.clip(a@v/(np.linalg.norm(a)*np.linalg.norm(v)),-1,1)))
    return deg
def add_model(s):
    h=IndexHand(s)
    q0=h.cfg.q.copy()
    q=q0.copy();q[h.idx]=h.path[0]
    h.cfg.update(q)
    extended=float(measure(h)); tip_ext=h.tips()[0].copy()
    q=q0.copy();q[h.idx]=h.path[-1]
    h.cfg.update(q)
    bent=float(measure(h)); tip_bent=h.tips()[0].copy()
    h.cfg.update(q0)
    motor_zero=float(measure(h))
    thumb_zero=float(angle(h))
    p=PairHand(s)
    start=np.degrees(p.joints());start[:2]=[-24.45,24.05]
    for _ in range(75):assert p.drive(start,1/30)=='OK'
    best=float(measure(p))
    assert best<1.2 and closure(p)<.05
    straight=q0.copy();straight[h.idx]=p.cfg.q.copy()[h.idx]
    p.close()
    h.renderer()
    return h,q0,straight,extended,bent,motor_zero,thumb_zero,best,tip_bent-tip_ext
def main():
    c='--check' in sys.argv;name=WIN+(' / TEST' if c else '')
    u=ctypes.windll.user32;u.FindWindowW.restype=wintypes.HWND
    if u.FindWindowW(None,name):return 4
    cv2.namedWindow(name,cv2.WINDOW_NORMAL);cv2.resizeWindow(name,1140,670)
    canvas=np.full((670,1140,3),(28,20,17),np.uint8)
    text(canvas,'Building closed-chain index sweep (simulation only)...',25,55,(158,238,165),.67)
    cv2.imshow(name,canvas);cv2.waitKey(1)
    v=View();v.az=-90.;v.el=4.
    cv2.setMouseCallback(name,v.mouse)
    sides={s:add_model(s) for s in ['Right','Left']}
    t=time.perf_counter();count=0;side='Right';hold=False;mode='SWEEP';seq=0;old=0.;prev=t
    while cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)>=1:
        now=time.perf_counter();delta=now-prev;prev=now
        if not hold:seq+=delta
        h,q0,straight,extended,bent,motor_zero,thumb_zero,best,travel=sides[side]
        q=q0.copy()
        pct=(1-np.cos((seq%9)*2*np.pi/9))*.5
        qold=q0.copy()
        if mode=='SWEEP':
            j=min(47,int(48*pct));u2=pct*48-j
            q[h.idx]=h.path[j];qold[h.idx]=h.path[j+1]
            vv=np.zeros(h.m.nv)
            mj.mj_differentiatePos(h.m,vv,1.,q,qold);mj.mj_integratePos(h.m,q,vv,u2)
        elif mode=='STRAIGHTER':
            q=straight.copy()
        h.cfg.update(q)
        bend=measure(h);closed=closure(h)
        assert closed<.1
        h.cam.azimuth=v.az+180;h.cam.elevation=-v.el;h.cam.distance=.31/v.zoom
        h.render.update_scene(h.d,camera=h.cam,scene_option=h.option)
        for g in h.render.scene.geoms[:h.render.scene.ngeom]:
            if g.objtype==mj.mjtObj.mjOBJ_GEOM and g.objid>=0 and h.m.body(int(h.m.geom_bodyid[g.objid])).name.endswith('_target'):g.rgba[3]=0.
        h.render.update_scene(h.d,camera=h.cam,scene_option=h.option)
        scene=h.render.scene
        for g in scene.geoms[:scene.ngeom]:
            if g.objtype==mj.mjtObj.mjOBJ_GEOM and g.objid>=0 and h.m.body(int(h.m.geom_bodyid[g.objid])).name.endswith('_target'):g.rgba[3]=0.
        vid=h.m.site('tip1').id;b=int(h.m.site_bodyid[vid]);p=int(h.m.body_parentid[b]);a=int(h.m.body_parentid[p])
        # Three markers/lines show exactly the two vectors used to measure the bend.
        xyz=[h.d.xpos[a].copy(),h.d.xpos[p].copy(),h.d.site('tip1').xpos.copy()]
        for k in range(2):
            geom=scene.geoms[scene.ngeom]
            mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array([.17,.95,.35,1.],dtype=np.float32))
            mj.mjv_connector(geom,mj.mjtGeom.mjGEOM_CAPSULE,.0017,xyz[k],xyz[k+1])
            scene.ngeom+=1
        for point in xyz:
            geom=scene.geoms[scene.ngeom]
            mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_SPHERE,np.array([.004,0,0]),point,np.eye(3).ravel(),np.array([.94,.93,.32,1.],dtype=np.float32))
            scene.ngeom+=1
        canvas[:]=(28,20,17)
        canvas[80:530,19:519]=cv2.cvtColor(h.render.render(),cv2.COLOR_RGB2BGR)
        text(canvas,'INDEX ZERO AND TRAVEL  /  OFFICIAL ENHANCED HAND',18,34,(159,238,170),.70)
        text(canvas,'Automated loop, camera untouched. Yellow = measured points on the index.',18,61,(187,203,190),.49)
        text(canvas,'MEASURED MACHINE BEND',554,112,(162,239,175),.62)
        text(canvas,f'{bend:.2f} deg   {side.upper()}   {mode}'+('   PAUSED' if hold else ''),553,155,(227,234,209),.68)
        text(canvas,'0 deg = the two link vectors aligned',555,183,(177,188,183),.51)
        if mode=='SWEEP':
            cv2.rectangle(canvas,(552,201),(1089,213),(64,61,58),-1)
            cv2.rectangle(canvas,(552,201),(552+round(537*pct),213),(132,232,153),-1)
            text(canvas,f'{pct*100:.0f}% OF LIVE TRIAL CURVE',554,239,(155,238,168),.51)
        text(canvas,f'1   Trial 0%: {extended:.2f} deg',554,287,(217,216,209),.57)
        text(canvas,f'     Trial 100%: {bent:.2f} deg',554,317,(217,216,209),.57)
        text(canvas,f'2   More extended sample: {best:.2f} deg (not applied live)',554,354,(159,238,170),.54)
        text(canvas,f'3   Official motor-zero: index {motor_zero:.1f} deg / thumb {thumb_zero:.1f} deg',554,391,(218,213,198),.50)
        text(canvas,f'Tip displacement  {np.linalg.norm(travel)*1000:.1f} mm  /  palm Z {travel[2]*1000:+.1f} mm',554,440,(177,220,203),.51)
        text(canvas,f'Closed linkage gap {closed:.4f} mm',554,473,(155,163,157),.47)
        text(canvas,'Input Zero is another thing: live estimated bend <= 5 deg maps to 0%.',22,567,(196,219,213),.57)
        text(canvas,'1 loop   2 more extended sample   3 motor zero   L/R side   Space pause',22,610,(194,225,198),.54)
        text(canvas,'Drag change view   Wheel zoom   0 reset view   Q close   NO CAMERA OR HARDWARE',22,644,(178,194,186),.53)
        cv2.imshow(name,canvas)
        key=cv2.waitKey(1)&255
        if key==27 or key==ord('q'):break
        if key==ord(' '):hold=not hold
        if key==ord('1'):seq=0.;mode='SWEEP';hold=False
        if key==ord('2'):mode='STRAIGHTER'
        if key==ord('3'):mode='MOTOR ZERO'
        if key==ord('l'):side='Left'
        if key==ord('r'):side='Right'
        if key==ord('0'):v.reset();v.az=-90.;v.el=4.
        count+=1
        if count%25==0 and not c:
            (BASE/'results/index_sweep_status.txt').write_text(f'{time.strftime("%H:%M:%S")} visible=1 no_camera=true {side} {mode} pct={pct:.3f} bend={bend:.2f} closed_mm={closed:.6f}',encoding='utf-8')
        if c and count==60:
            print('SWEEP PASS',count,'frames',flush=True)
            cv2.imwrite(str(BASE/'results/index_sweep_SYNTHETIC.png'),canvas)
            break
    for m in sides.values():m[0].close()
    cv2.destroyAllWindows()
if __name__=='__main__':sys.exit(main())
