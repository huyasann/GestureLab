"""Independent official Enhanced model traversal. No camera, no hardware."""
import ctypes,sys,time,json
import cv2
import numpy as np
from hand_sim import Hand, SIDES, BASE, mj
from reach_v2 import lut,map_target
from target_audit import synthetic
from target_panel import text
NAME='GestureLab  /  Enhanced Four-Finger Travel  /  SIM ONLY'
OUT=BASE/'results'
COLS=[(117,231,118),(90,216,250),(241,151,240),(230,221,92)]
LABEL=['INDEX','MIDDLE','RING','THUMB']
def target(side,t):
    # Follow three mesh-specific reachable finger arcs and thumb opposition.
    # Vary side-to-side slightly and continuously, no model limit changes.
    return map_target(np.tile([t,.53*np.sin(np.pi*t)],(4,1)),side)
def verify_state(hand):
    # Keep the real linked geometry. Do not sample random motor qpos independently.
    mj.mj_forward(hand.m,hand.d)
    mask=hand.d.efc_type[:hand.d.nefc]==mj.mjtConstraint.mjCNSTR_EQUALITY
    e=hand.d.efc_pos[:hand.d.nefc][mask]
    if hand.m.neq!=20 or not len(e):raise RuntimeError('Missing linkage constraints.')
    if np.max(abs(e))>1e-4:raise RuntimeError('Closure residual exceeds 0.1 mm.')
    j=hand.joints()
    if np.any(j<hand.bounds[:,0]-1e-6) or np.any(j>hand.bounds[:,1]+1e-6):raise RuntimeError('Motor limit')
    return float(abs(e).max()*1000),hand.d.ncon
def compute_track(side):
    h=Hand(side)
    data=[]
    mx=con=0
    for a in np.linspace(0,1,25):
        for _ in range(32):
            if h.step(target(side,a),.0333)!='OK':raise RuntimeError('IK failed')
        r,c=verify_state(h)
        mx=max(mx,r);con=max(con,c);data.append(h.tips()*1000)
    h.close()
    return np.array(data),mx,con
def gg(a):
    return np.round(a,1).tolist()
def project_panel(img,xy,paths,v1,tip,side,axis,selected):
    x0,y0=xy
    w,h=332,352
    chosen='X' if axis==0 else 'Y'
    cv2.rectangle(img,(x0,y0),(x0+w,y0+h),(31,22,17),-1)
    text(img,chosen+'-Z    (mm)',x0+18,y0+24,(140,246,166),.56)
    scale=1.22; cx=x0+w//2; cz=y0+h-41
    def p(a,z):return round(cx+scale*a),round(cz-scale*z)
    for a in range(-100,101,25):
        cv2.line(img,p(a,0),p(a,200),(64,49,43) if a else (90,71,57),1,cv2.LINE_AA)
        if a%50==0:text(img,str(a),p(a,0)[0]-10,cz+16,(166,151,136),.41)
    for z in range(0,201,25):
        cv2.line(img,p(-105,z),p(104,z),(64,49,43) if z else (90,71,57),1,cv2.LINE_AA)
        if z%50==0:text(img,str(z),x0+6,p(-105,z)[1]+4,(166,151,136),.41)
    for f,c in enumerate(COLS):
        pts=np.array([p(v[axis],v[2]) for v in paths[:,f]],dtype=np.int32)
        cv2.polylines(img,[pts],False,c,1 if f!=selected else 3,cv2.LINE_AA)
        cv2.circle(img,tuple(pts[0]),4,c,1,cv2.LINE_AA)
        cv2.circle(img,tuple(pts[-1]),4,c,-1,cv2.LINE_AA)
        cv2.circle(img,p(tip[f,axis],tip[f,2]),4,c,1,cv2.LINE_AA)
    cc=((124,137,255),(188,188,188))
    if selected is not None:
        for clip,c in zip(v1,cc):
            ps=np.array([p(v[axis],v[2]) for v in clip[:,selected]],dtype=np.int32)
            for j in range(len(ps)-1):
                # dashed red = V1 solver goal, dashed grey = V1 actual.
                a=ps[j];b=ps[j+1]
                for q in np.linspace(0.,.8,max(1,round(np.linalg.norm(b-a)/8))):
                    start=(a+q*(b-a)).astype(int)
                    end=(a+min(1.,q+.12)*(b-a)).astype(int)
                    cv2.line(img,tuple(start),tuple(end),c,1,cv2.LINE_AA)
    text(img,'Hollow = open       Solid = bent',x0+18,y0+h-8,(151,154,155),.42)
def main():
    check='--check' in sys.argv
    u=ctypes.windll.user32
    if u.FindWindowW(None,NAME):return 4
    cv2.namedWindow(NAME,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(NAME,1350,745)
    art=np.full((745,1350,3),(25,21,17),np.uint8)
    text(art,'Preparing measured paths from closed-chain model ...',32,100,(132,247,170),.78)
    cv2.imshow(NAME,art);cv2.waitKey(1)
    h={s:Hand(s) for s in SIDES}
    for v in h.values():v.renderer()
    v1db=json.loads((OUT/'v1_target_audit.json').read_text(encoding='utf-8'))['synthetic']
    v1={s:[np.array([d[key] for d in v1db if d['side']==s]) for key in ('sent_mm','actual_mm')] for s in SIDES}
    paths={}; rec={}
    try:
        for s in SIDES:
            paths[s],err,contacts=compute_track(s)
            rec[s]=dict(samples=len(paths[s]),xyz_open_mm=gg(paths[s][0]),xyz_bent_mm=gg(paths[s][-1]),xyz_min_mm=gg(paths[s].min(axis=0)),xyz_max_mm=gg(paths[s].max(axis=0)),travel_mm=gg(np.linalg.norm(paths[s][-1]-paths[s][0],axis=1)),linkage_max_error_mm=err,model_reported_contacts_max=contacts)
        if check:(OUT/'range_demo_check.json').write_text(json.dumps(rec,indent=2),encoding='utf-8')
        side='Right';t=time.perf_counter();last=t;sel=2;orbit=True;counter=0
        # No logging of users: this demo cannot open a video device.
        while cv2.getWindowProperty(NAME,cv2.WND_PROP_VISIBLE)>=1:
            now=time.perf_counter();a=(1-np.cos((now-t)*2*np.pi/7))/2
            m=h[side];dt=max(.01,now-last);last=now
            assertion=m.step(target(side,a),dt)
            if assertion!='OK':raise RuntimeError(assertion)
            verify_state(m)
            canvas=art.copy();canvas[:]=(25,21,17)
            m.cam.azimuth=(174 if side=='Right' else 186)+(46*np.sin((now-t)*.7) if orbit else 0)
            m.cam.elevation=-12
            # The control targets are not required for model-only range: hide 4 red marker geom.
            m.render.update_scene(m.d,camera=m.cam,scene_option=m.option)
            for g in m.render.scene.geoms[:m.render.scene.ngeom]:
                if g.objtype==mj.mjtObj.mjOBJ_GEOM and g.objid>=0:
                    bid=int(m.m.geom_bodyid[g.objid])
                    if m.m.body(bid).name.endswith('_target'):g.rgba[3]=0.
            pic=m.render.render()
            canvas[78:528,18:518]=cv2.cvtColor(pic,cv2.COLOR_RGB2BGR)
            text(canvas,'AMAZINGHAND ENHANCED   /   REAL MODEL MOTION, NOT CAMERA',18,37,(142,247,161),.76)
            text(canvas,f'{side.upper()}   /   OFFICIAL LINKAGE 20 CONSTRAINTS    /   {a*100:.0f}% TOWARDS BENT',20,60,sz=.50)
            text(canvas,'SIMULATION ONLY    |    NO CAMERA / NO HARDWARE',622,60,(212,210,155),.51)
            xy=m.tips()*1000
            for i,ax in enumerate([0,1]):project_panel(canvas,(545+i*376,82),paths[side],v1[side],xy,side,ax,sel)
            text(canvas,'Solid paths: model travel   /   Dashed: V1 red goal vs grey actual',545,458,(180,205,204),.5)
            text(canvas,'1 - 4 select V1 overlay  |  A all model paths only  |  R / L  |  O orbit  |  Q quit',545,481,(193,192,181),.5)
            text(canvas,'One sampled arc per finger. Not the full reachable volume or a real-hand limit test.',545,504,(163,160,151),.46)
            text(canvas,'FINGER      ENDPOINT MOTION     OPEN (X / Y / Z)     BENT (X / Y / Z)    SPAN (X / Y / Z)',24,568,(161,226,182),.59)
            op=np.asarray(rec[side]['xyz_open_mm']);cl=np.asarray(rec[side]['xyz_bent_mm'])
            span=np.asarray(rec[side]['xyz_max_mm'])-np.asarray(rec[side]['xyz_min_mm'])
            def g(x):return ' / '.join([f'{w:+.0f}' for w in x])
            for i in range(4):
                y=606+36*i
                text(canvas,LABEL[i],24,y,COLS[i],.59)
                text(canvas,f"{rec[side]['travel_mm'][i]:.1f} mm",200,y,COLS[i],.57)
                text(canvas,g(op[i]),425,y,sz=.56)
                text(canvas,g(cl[i]),695,y,sz=.56)
                text(canvas,g(span[i]),1007,y,sz=.56)
                text(canvas,'mm',1270,y,sz=.48)
            cv2.imshow(NAME,canvas);k=cv2.waitKey(1)&255
            if k in (27,ord('q')):break
            if k in [ord(x) for x in '1234']:sel=k-49
            if k==ord('r'):side='Right'
            if k==ord('l'):side='Left'
            if k==ord('a'):sel=None
            if k==ord('o'):orbit=not orbit
            counter+=1
            if check and counter>=45:
                cv2.imwrite(str(OUT/'range_demo_SYNTHETIC.png'),canvas)
                print('RANGE OK, visible',cv2.getWindowProperty(NAME,cv2.WND_PROP_VISIBLE),'frames',counter,flush=True)
                break
            (OUT/'range_demo_status.txt').write_text(f"{time.strftime('%H:%M:%S')} render={counter} side={side} curl={a:.3f} no_camera=true tip_xyz_mm={gg(xy)}",encoding='utf-8') if counter%50==0 else None
    finally:
        for m in h.values():m.close()
        cv2.destroyAllWindows()
if __name__=='__main__':sys.exit(main())
