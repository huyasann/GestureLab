"""Same-frame 3D diagnostics, with original V1 filter and IK unchanged."""
import ctypes, sys, time
from ctypes import wintypes
import cv2,numpy as np
import engine as gl
from anatomical import canonical,HandSelector
from hand_sim import BASE,Hand,Filter,SIDES,project,unit,mj
from target_audit import probe,synthetic
from recognition_diag import metrics,LABELS,D
from target_panel import text
from target_orbit import View,COLS
BG=(25,20,17); PANEL=(37,28,23)
NAMES=['INDEX','MIDDLE','RING','THUMB']
TIPS=[8,12,16,4,20]
CONN=[(0,1),(0,5),(0,9),(0,13),(0,17),(5,9),(9,13),(13,17)]+[(j,j+1) for base in [1,5,9,13,17] for j in range(base,base+3)]
CAMS=(239,223,106); LOCAL=(238,159,209); RED=(118,142,255); GREEN=(127,243,144); TEXT=(227,220,214); DIM=(158,157,152)
LIVE='GestureLab  /  2D vs 3D Finger Bend  /  LOCAL CAMERA'
SAMPLE='GestureLab  /  2D vs 3D Finger Bend  /  SAMPLE ONLY'
LOCKS=['GestureLab   |   Live Camera','GestureLab  /  AmazingHand Enhanced  /  SIM ONLY','GestureLab  /  AmazingHand Enhanced v2  /  SIM ONLY','GestureLab  /  AmazingHand Enhanced V1  /  ANATOMICAL  /  SIM ONLY','GestureLab  /  AmazingHand Enhanced V2  /  ANATOMICAL  /  SIM ONLY','GestureLab  /  V1 Target Diagnostics  /  SIM ONLY','GestureLab  /  Synchronized 3D Diagnostic  /  LOCAL CAMERA','GestureLab  /  Synchronized 3D + Enhanced Hand  /  LOCAL CAMERA','GestureLab  /  RGB + Palm 3D + Enhanced Hand  /  LOCAL CAMERA',LIVE]
def palm_pts(points,side):
    p=points-points[0]
    z=unit(p[9]);x=unit(np.cross(-p[5] if side=='Right' else p[5],z));y=np.cross(z,x)
    return p@np.stack([x,-y,z]).T
def sample_row(samples,seq):
    if samples is None:
        a=40*(1-np.cos((seq%150)/149*np.pi*2))
        return [synthetic('Right',a)]
    return gl.run(samples[(seq//150)%len(samples)],'gesture')['targets']
def eligible(chosen,side):
    rows=[r for r in chosen if r['side_raw']==side and r['side_score']>=.8]
    if len(rows)!=1:return None
    p=np.asarray(rows[0]['mp_world_xyz_m'])
    return p if p.shape==(21,3) and np.isfinite(p).all() else None
def axes(panel,v,center,scale_x=.98):
    panel[:]=PANEL
    aa,ee=np.radians([v.az,v.el])
    r=np.array([-np.sin(aa),np.cos(aa),0])
    u=np.array([-np.cos(aa)*np.sin(ee),-np.sin(aa)*np.sin(ee),np.cos(ee)])
    width,height=panel.shape[1],panel.shape[0]
    def p(xyz):
        w=np.asarray(xyz)-center
        s=scale_x*v.zoom
        return np.rint(np.stack([width*.5+(w@r)*s,height*.57-(w@u)*s],axis=-1)).astype(np.int32)
    cv2.rectangle(panel,(0,0),(width-1,height-1),(72,58,50),1)
    for l,c,i in zip('XYZ',COLS,range(3)):
        a=np.eye(3)[i]*120
        b=p(a)
        cv2.arrowedLine(panel,tuple(p([0,0,0])),tuple(b),c,1,cv2.LINE_AA,tipLength=.07)
        if 8<b[0]<width-28 and 55<b[1]<height-32:text(panel,'+'+l,int(b[0])+4,int(b[1])+2,c,.48)
        for n in [50,100]:
            xx,yy=p(a*n/120.)
            if 8<xx<width-28 and 55<yy<height-32:
                cv2.circle(panel,(xx,yy),2,c,-1)
                text(panel,str(n),xx+3,yy-3,c,.33)
    return p
def skeleton(panel,p,points,f,selected_color,ghost=False):
    if points is None:return
    a=p(points)
    for j,k in CONN:
        c=(96,83,72) if ghost else (117,166,191)
        cv2.line(panel,tuple(a[j]),tuple(a[k]),c,1,cv2.LINE_AA)
    if ghost:
        cv2.circle(panel,tuple(a[TIPS[f]]),6,(143,137,121),1,cv2.LINE_AA);return
    for i,q in enumerate(a):
        cv2.circle(panel,tuple(q),3 if i==0 else 2,(200,211,207),-1,cv2.LINE_AA)
    cv2.circle(panel,tuple(a[TIPS[f]]),7,selected_color,2,cv2.LINE_AA)
def robot(panel,q,R,W,f):
    if W is not None:
        for z,c in [(W['red'],(122,95,113)),(W['actual'],(79,119,95))]:
            cv2.circle(panel,tuple(q(z[f])),8,c,1,cv2.LINE_AA)
    if R is None:return
    for j,(t,g) in enumerate(zip(q(R['red']),q(R['actual']))):
        cv2.line(panel,tuple(t),tuple(g),DIM,1 if j!=f else 2,cv2.LINE_AA)
        cv2.circle(panel,tuple(t),8 if j==f else 4,RED,2 if j==f else 1,cv2.LINE_AA)
        cv2.circle(panel,tuple(g),6 if j==f else 3,GREEN,-1,cv2.LINE_AA)
def triple(v):return '  /  '.join(f'{n:+.1f}' for n in v)
def model_panel(panel,h,v,row,f):
    if row is not None and not np.allclose(h.tips()*1000,row['actual'],atol=.001):
        raise RuntimeError('Model pose is not the diagnosed frame')
    h.cam.azimuth=v.az+180
    h.cam.elevation=-v.el
    h.cam.distance=.35/v.zoom
    h.render.update_scene(h.d,camera=h.cam,scene_option=h.option)
    for g in h.render.scene.geoms[:h.render.scene.ngeom]:
        if g.objtype==mj.mjtObj.mjOBJ_GEOM and g.objid>=0:
            if h.m.body(int(h.m.geom_bodyid[g.objid])).name.endswith('_target'):
                g.rgba[3]=0.
    panel[:]=cv2.cvtColor(h.render.render(),cv2.COLOR_RGB2BGR)
    text(panel,'3  OFFICIAL ENHANCED MODEL',14,27,(150,240,177),.56)
    text(panel,'Same-frame simulated joint pose  /  no hardware',14,49,TEXT,.47)
    if row is None:
        text(panel,'No current match; model holds last pose',14,332,(177,213,234),.48)
    else:
        text(panel,f"{LABELS[f]}  /  tip to target {row['gap'][f]:.1f} mm",14,334,(193,227,210),.47)
def rgb_panel(panel,picture,pub,frozen,row=None,selected=0,overlay=True):
    panel[:]=PANEL
    if picture is None:text(panel,'Waiting for image...',16,99,DIM,.56)
    else:
        ih,iw=picture.shape[:2]
        hh,ww=panel.shape[:2]
        k=min((ww-24)/max(1,iw),(hh-70)/max(1,ih))
        resized=cv2.resize(picture,(round(iw*k),round(ih*k)),interpolation=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR)
        y=55+(hh-67-resized.shape[0])//2
        x=(ww-resized.shape[1])//2
        panel[y:y+resized.shape[0],x:x+resized.shape[1]]=resized
        if overlay and row is not None:
            uv=np.rint(np.array([x,y])+np.asarray(row['xy'])*k).astype(np.int32)
            for a,b in CONN:
                on=(a,b) in list(zip(D[selected],D[selected][1:]))
                cv2.line(panel,tuple(uv[a]),tuple(uv[b]),(120,246,255) if on else (98,226,159),3 if on else 1,cv2.LINE_AA)
            for q in D[selected]:
                cv2.circle(panel,tuple(uv[q]),5,(87,249,255),-1,cv2.LINE_AA)
    text(panel,'1  '+('PUBLIC RGB SAMPLE' if pub else 'LOCAL RGB CAMERA')+('  [PAUSED]' if frozen else ''),14,27,CAMS,.56)
    text(panel,'Same frame  /  T: toggle 2D landmarks',14,49,TEXT,.47)
def drawing(canvas,view,row,base,f,stamp,status,fps,tag,frozen,router,side,h,picture,pub,overlay):
    canvas[:]=BG
    text(canvas,'FINGER BEND   /   SAME CAMERA FRAME   /   2D VS ESTIMATED 3D',21,29,(155,248,170),.72)
    suf='  /  PAUSED' if frozen else ''
    text(canvas,f'#{stamp}   {tag}    {side.upper()} {NAMES[f]}   {router.mode}   {status}   {fps:.1f} FPS'+suf,22,54,TEXT,.53)
    shifts=[20,495,970]
    keys=['camera','palm','red']
    cals=[CAMS,LOCAL,RED]
    titles=['1  MEDIAPIPE 3D (ESTIMATED)','2  SAME 3D IN PALM FRAME','3  ROBOT IK (RED / TIP)']
    legends=['Wrist-relative; model axes, not depth range','Wrist 0; X normal, Y across, Z along palm','Actual tip green; line = difference to target']
    rgb_panel(canvas[76:438,20:468],picture,pub,frozen,row,f,overlay)
    for k in [1]:
        x,key,c,title=shifts[k],keys[k],cals[k],titles[k]
        panel=canvas[76:438,x:x+448]
        # Same units across the room; centered on each frame's wrist and palm.
        focus=[0.,0.,0. if k==0 else 65.]
        q=axes(panel,view,np.array(focus),.88 if k==0 else 1.08)
        if k<2:
            skeleton(panel,q,base[key] if base else None,f,c,True)
            skeleton(panel,q,row[key] if row else None,f,c)
        else:
            robot(panel,q,row,base,f)
        text(panel,title,14,27,c,.56)
        text(panel,legends[k],14,49,TEXT,.47)
        if row is None:text(panel,'No current matched pair',14,333,DIM,.51)
    model_panel(canvas[76:438,970:1418],h,view,row,[0,1,2,-1,3][f])
    text(canvas,'Same MediaPipe frame. 0 deg = straight; bend is not the distance between neighboring fingers.',21,466,TEXT,.56)
    def two(a):return ' / '.join('--' if not np.isfinite(x) else f'{x:.0f}' for x in a)
    for s,x in [('FINGER',20),('RGB 2D  PIP / DIP (deg)',207),('EST. 3D  PIP / DIP (deg)',493),('3D W/O Z  PIP / DIP',805),('WEAKEST 2D SEGMENT',1101)]:
        text(canvas,s,x,499,DIM,.47)
    for j,nm in enumerate(LABELS):
        y=530+j*29;c=(122,245,244) if f==j else TEXT
        cv2.rectangle(canvas,(17,y-18),(1417,y+6),(51,41,29) if f==j else (35,28,25),-1)
        text(canvas,nm+(' (MCP/IP)' if j==4 else ''),23,y,c,.51)
        if row is None:continue
        ri=row['angles'][j]
        text(canvas,two(ri['b2']),207,y,c,.55)
        text(canvas,two(ri['b3']),493,y,c,.55)
        text(canvas,two(ri['model_xy']),805,y,c,.52)
        text(canvas,f"{ri['pixels']:.0f} px"+('  /  WEAK VIEW' if ri['weak'] else ''),1101,y,(110,187,249) if ri['weak'] else c,.50)
    if row:
        z=row['angles'][f]['depth']
        text(canvas,'Camera-model Z from finger base, next / next / tip: '+triple(z)+' mm (estimated; not a depth sensor).',22,687,DIM,.48)
    text(canvas,'Space freeze same frame | T 2D overlay | 1-5 finger (4 pinky, 5 thumb) | Drag orbit | wheel zoom | Q quit',23,726,(179,220,203),.56)
    text(canvas,'Weak 2D projected segments may be foreshortened. Neither angle is ground truth. No recording or hardware.',23,751,DIM,.48)
def main():
    synth='--synthetic' in sys.argv
    check='--check' in sys.argv
    public='--demo' in sys.argv or check
    demo=synth or public
    win=(SAMPLE+(' / TEST' if check else '')) if demo else LIVE
    status_path=BASE/'results'/('recognition_sample_status.txt' if demo else 'recognition_live_status.txt')
    u=ctypes.windll.user32
    u.FindWindowW.restype=wintypes.HWND
    def busy(name):
        w=u.FindWindowW(None,name)
        # An existing V1 diagnosis using a synthetic sample does not hold a camera.
        if w and name=='GestureLab  /  V1 Target Diagnostics  /  SIM ONLY':
            other=BASE/'results'/'target_diag_status.txt'
            if other.exists() and time.time()-other.stat().st_mtime<4 and 'backend=SAMPLE' in other.read_text(encoding='utf-8'):
                return False
        return bool(w)
    if any(busy(n) for n in ([win] if demo else LOCKS)):
        u.MessageBoxW(0,'请在已有实时摄像头窗口按 Q，退出后再开同步诊断。现在没有打开第二路摄像头。','GestureLab',64)
        return 4
    cap=None
    view=View()
    cv2.namedWindow(win,cv2.WINDOW_NORMAL);cv2.resizeWindow(win,1440,770);cv2.setMouseCallback(win,view.mouse)
    canvas=np.full((770,1440,3),BG,np.uint8)
    text(canvas,'Opening synchronized 3D diagnostics...',21,34,(155,248,170),.72)
    cv2.imshow(win,canvas);cv2.waitKey(1)
    sims={s:Hand(s) for s in SIDES};filters={s:Filter(s) for s in SIDES};router=HandSelector()
    frames=None
    if public:
        frames=[gl.read_image(BASE/'assets'/f'{k}.jpg') for k in ['victory','thumbs_up','pointing_up']]
    for h in sims.values():
        h.renderer()
        h.render.close()
        h.render=mj.Renderer(h.m,height=362,width=448)
    f=2;seq=0;freeze=False;driver=False;snap=None;baseline={};side='Right';status='OPENING';recorded=None;picture=None;overlay=True
    n=0;last=stamp=time.perf_counter();fps=0.;succeeded=0;bad=0;loops=0;blank=None
    def state(s):status_path.write_text(time.strftime('%H:%M:%S')+' '+s,encoding='utf-8')
    try:
        if not demo:
            cap=cv2.VideoCapture(0,cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release();cap=cv2.VideoCapture(0,cv2.CAP_MSMF)
            if not cap.isOpened():
                state('camera unavailable')
                u.MessageBoxW(0,'摄像头未打开，请查看是否被占用或 Windows 隐私权限。','GestureLab',64)
                return 2
        while cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)>=1:
            now=time.perf_counter()
            if not freeze:
                seq+=1
                if demo:
                    rows=sample_row(frames,seq)
                    picture=None if frames is None else frames[(seq//150)%len(frames)]
                else:
                    ok,img=cap.read()
                    if not ok or img is None:
                        bad+=1;state(f'camera read failure={bad}')
                        if bad>12:return 3
                        if cv2.waitKey(80) in (27,ord('q')):break
                        continue
                    bad=0
                    frame=canonical(img,driver)
                    blank=frame.std()<2
                    rows=gl.run(frame,'gesture')['targets']
                    picture=frame
                    del img,frame
                side,chosen,sw=router.choose(rows)
                h= sims[side];filt=filters[side]
                if sw:filt.reset()
                dt=now-last;last=now
                g,status=filt.feed(chosen,now)
                if not chosen and rows:status='WAIT / VERIFY SIDE'
                snap=None
                if g is not None:
                    points=eligible(chosen,side)
                    assert points is not None
                    ik=h.step(g,dt)
                    if ik!='OK':status='IK HOLD / '+ik
                    else:
                        rr=probe(filt,[r for r in chosen if r['side_raw']==side and r['side_score']>=.8],now,g,h)
                        assert rr is not None
                        pp=palm_pts(points,side)
                        assert np.allclose(pp[TIPS],rr['local'],atol=1e-6)
                        snap=dict(camera=(points-points[0])*1000,palm=pp*1000,
                            adjusted=rr['adjusted']*1000,clamped=rr['clamped']*1000,red=rr['sent']*1000,
                            actual=rr['actual']*1000,cut=rr['delta'][:,0],gap=rr['error_mm'])
                        chosen_row=[r for r in chosen if r['side_raw']==side and r['side_score']>=.8][0]
                        if 'xy_px' in chosen_row and picture is not None:
                            snap['xy']=chosen_row['xy_px']
                            snap['angles']=metrics(snap['xy'],points,picture.shape[1])
                        else:
                            snap['xy']=(points[:,:2]*1000+250)
                            snap['angles']=metrics(snap['xy'],points,500)
                        recorded=seq
                        succeeded+=1
                        if demo and side not in baseline:baseline[side]=snap
            drawing(canvas,view,snap,baseline.get(side),f,seq,status,fps,
                'PUBLIC SAMPLE' if public else 'SYNTHETIC INPUT' if synth else 'LOCAL CAMERA',freeze,router,side,sims[side],picture,demo,overlay)
            cv2.imshow(win,canvas)
            key=cv2.waitKey(1)&255
            if key in (27,ord('q')):break
            if key in (49,50,51,52,53):f=key-49
            if key==ord('t'):overlay=not overlay
            if key==ord(' '):
                freeze=not freeze
                if not freeze:last=now
            if key==ord('s') and snap is not None:baseline[side]=snap
            if key==ord('0'):view.reset()
            if key in (ord('a'),ord('l'),ord('r')):
                router.set({'a':'Auto','l':'Left','r':'Right'}[chr(key)])
                freeze=False
            if key==ord('b') and not demo:
                driver=not driver;router.set('Auto');filters={s:Filter(s) for s in SIDES};baseline={};freeze=False
            if key==ord('c'):
                filters[side].calibrate();baseline.pop(side,None);freeze=False
            n+=1;loops+=1
            if now-stamp>=1:
                fps=n/(now-stamp)
                state(f'visible=1 demo={demo} seq={seq} reconstruction_frames={succeeded} side={side} state={status} baseline={side in baseline} frozen={freeze} fps={fps:.1f} blank={blank}')
                n=0;stamp=now
            if check and loops>=36:
                assert succeeded>20 and snap is not None and recorded==seq
                assert snap['cut'][2]>50 and picture is not None and np.std(canvas[142:400,38:441])>10
                cv2.imwrite(str(BASE/'results/recognition_PUBLIC.png'),canvas)
                print('BEND DIAG PASS:',succeeded,'frames, visible',cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE),'cut ring',snap['cut'][2],flush=True)
                break
    finally:
        if cap is not None:cap.release()
        for h in sims.values():h.close()
        cv2.destroyAllWindows();state(f'closed demo={demo} reconstructed_frames={succeeded}')
    return 0
if __name__=='__main__':sys.exit(main())
