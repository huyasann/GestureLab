"""Same-frame 3D diagnostics, with original V1 filter and IK unchanged."""
import ctypes, sys, time
from ctypes import wintypes
import cv2,numpy as np
import engine as gl
from anatomical import canonical,HandSelector
from hand_sim import BASE,Hand,Filter,SIDES,project,unit,mj
from flexthumb import palm_size,clearance
from flex_sway_root import FlexRootSway
from target_audit import probe,synthetic
from target_panel import text
from target_orbit import COLS
from palm_view_align import PalmView
BG=(25,20,17); PANEL=(37,28,23)
NAMES=['INDEX','MIDDLE','RING','THUMB']
TIPS=[8,12,16,4]
CONN=[(0,1),(0,5),(0,9),(0,13),(0,17),(5,9),(9,13),(13,17)]+[(j,j+1) for base in [1,5,9,13,17] for j in range(base,base+3)]
CAMS=(239,223,106); LOCAL=(238,159,209); RED=(118,142,255); GREEN=(127,243,144); TEXT=(227,220,214); DIM=(158,157,152)
LIVE='GestureLab  /  Stable Root Sway - Natural Grip  /  LOCAL CAMERA'
SAMPLE='GestureLab  /  Stable Root Sway - Natural Grip  /  SAMPLE ONLY'
LOCKS=['GestureLab   |   Live Camera','GestureLab  /  AmazingHand Enhanced  /  SIM ONLY','GestureLab  /  AmazingHand Enhanced v2  /  SIM ONLY','GestureLab  /  AmazingHand Enhanced V1  /  ANATOMICAL  /  SIM ONLY','GestureLab  /  AmazingHand Enhanced V2  /  ANATOMICAL  /  SIM ONLY','GestureLab  /  V1 Target Diagnostics  /  SIM ONLY','GestureLab  /  Synchronized 3D Diagnostic  /  LOCAL CAMERA','GestureLab  /  Synchronized 3D + Enhanced Hand  /  LOCAL CAMERA','GestureLab  /  RGB + Palm 3D + Enhanced Hand  /  LOCAL CAMERA','GestureLab  /  Index Flexion Trial  /  LOCAL CAMERA','GestureLab  /  Four Independent Flexion  /  LOCAL CAMERA','GestureLab  /  Thumb Two-Axis Trial  /  LOCAL CAMERA','GestureLab  /  Thumb Distal to In-Out  /  LOCAL CAMERA','GestureLab  /  Thumb Grip vs Sway  /  LOCAL CAMERA','GestureLab  /  Palm Views Aligned - Grip and Sway  /  LOCAL CAMERA','GestureLab  /  Grip Arc - Palm Views Aligned  /  LOCAL CAMERA','GestureLab  /  Palm-Center Grip - Aligned  /  LOCAL CAMERA','GestureLab  /  Palm Grip - Sway Calibration  /  LOCAL CAMERA','GestureLab  /  Natural Thumb Grip - Calibrated Sway  /  LOCAL CAMERA',LIVE]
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
    r,u,_=v.basis()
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
    v.robot_camera(h.cam)
    h.render.update_scene(h.d,camera=h.cam,scene_option=h.option)
    for g in h.render.scene.geoms[:h.render.scene.ngeom]:
        if g.objtype==mj.mjtObj.mjOBJ_GEOM and g.objid>=0:
            if h.m.body(int(h.m.geom_bodyid[g.objid])).name.endswith('_target'):
                g.rgba[3]=0.
    panel[:]=cv2.cvtColor(h.render.render(),cv2.COLOR_RGB2BGR)
    if v.mirror:panel[:]=cv2.flip(panel,1)
    text(panel,'3  OFFICIAL ENHANCED MODEL',14,27,(150,240,177),.56)
    text(panel,v.label()+'  |  SAME FRAME',14,49,TEXT,.47)
    if row is None:
        text(panel,'No current match; model holds last pose',14,332,(177,213,234),.48)
    else:
        info=(f'THUMB GAP TO PALM-CENTER {palm_size(h)[0]:.0f} mm  |  FACE ANGLE {palm_size(h)[1]:.0f} deg' if f==3 else f'{NAMES[f]} CURVE  /  {h.fractions[f]*100:.0f}% FLEX ONLY')
        text(panel,info,14,334,(193,227,210),.47)
def rgb_panel(panel,picture,pub,frozen):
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
    text(panel,'1  '+('PUBLIC RGB SAMPLE' if pub else 'LOCAL RGB CAMERA')+('  [PAUSED]' if frozen else ''),14,27,CAMS,.56)
    text(panel,'Same input frame  /  not saving video',14,49,TEXT,.47)
def drawing(canvas,view,row,base,f,stamp,status,fps,tag,frozen,router,side,h,picture,pub):
    canvas[:]=BG
    text(canvas,'NATURAL THUMB-ONLY GRIP   /   SAME ALIGNED VIEWS',21,29,(155,248,170),.72)
    suf='  /  PAUSED' if frozen else ''
    text(canvas,f'#{stamp}   {tag}    {side.upper()} {NAMES[f]}   {router.mode}   {status}   {fps:.1f} FPS'+suf,22,54,TEXT,.53)
    shifts=[20,495,970]
    keys=['camera','palm','red']
    cals=[CAMS,LOCAL,RED]
    titles=['1  MEDIAPIPE 3D (ESTIMATED)','2  SAME 3D IN PALM FRAME','3  ROBOT IK (RED / TIP)']
    legends=['Wrist-relative; model axes, not depth range','Wrist 0; X normal, Y across, Z along palm','Actual tip green; line = difference to target']
    rgb_panel(canvas[76:438,20:468],picture,pub,frozen)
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
        text(panel,view.label()+'  |  SAME FRAME',14,49,TEXT,.47)
        if row is None:text(panel,'No current matched pair',14,333,DIM,.51)
    model_panel(canvas[76:438,970:1418],h,view,row,f)
    if h.thumb_raw is None:
        obs='input waiting'
    else:
        obs=f'joint {h.thumb.joint_drive*100:.0f}% / root approach {h.thumb.reach_drive*100:.0f}% / sway {h.thumb_raw[1]:+.0f}d'
    sw=h.sway()
    state=('ROOT VIEW HOLD / ' if h.thumb_raw is not None and not h.thumb.root_valid else '')+('INPUT MAX / ' if any(h.thumb.limited) else '')+h.thumb_status+' / '+h.thumb.calibration
    text(canvas,f'GRIP {h.thumb_mix[0]*100:3.0f}%  |  SWAY {sw*100:+.0f}%  |  {obs}  |  SHELL {clearance(h,h.pairs):.1f}mm  |  {state}',21,466,TEXT,.54)
    text(canvas,'COORDINATE STAGE',23,499,DIM,.49)
    text(canvas,'CURRENT XYZ (mm)',434,499,DIM,.49)
    text(canvas,'CHANGE FROM S BASELINE (mm)',781,499,DIM,.49)
    text(canvas,'CENTERED / INDEPENDENT AXIS LABELS',1123,499,DIM,.42)
    rows=[('camera','01   MediaPipe wrist-relative',CAMS),('palm','02   Palm XYZ (basis transform)',LOCAL),
          ('adjusted','03   Old V1 mapping (reference)',(115,189,250)),('clamped','04   Old V1 clip (reference)',(220,155,244)),
          ('red','05   Red: sent to IK',RED),('actual','06   Actual: model tip',GREEN)]
    for j,(key,label,c) in enumerate(rows):
        y=525+j*29
        cv2.rectangle(canvas,(17,y-18),(1417,y+6),(45,34,29) if j%2==0 else (35,28,25),-1)
        text(canvas,label,23,y,c,.51)
        value='--' if row is None else ('MODEL CURVE / NO XYZ TARGET' if key=='red' else triple(row[key][TIPS[f] if j<2 else f]))
        text(canvas,value,434,y,TEXT,.52)
        d='Press S on an open hand' if base is None else '--'
        if row is not None and base is not None:
            i=TIPS[f] if j<2 else f
            d='--' if key=='red' else triple(row[key][i]-base[key][i])
        text(canvas,d,781,y,c,.52)
        if row is not None and key=='clamped':
            text(canvas,f"X clip removed {row['cut'][f]:.1f} mm",1123,y,(137,189,252),.50)
        if row is not None and key=='actual':
            text(canvas,f"Flex curve {h.fractions[f]*100:.0f}%",1123,y,GREEN,.50)
    text(canvas,'S set open baseline  |  Space pause same frame  |  1-4 finger  |  shared drag / zoom  |  0 palm front  |  M mirror',23,713,(199,228,213),.57)
    text(canvas,'A/R/L side  |  B driver flip  |  U reverse sway | C center, [ outward end, ] inward end  |  Q/Esc quit.  NO VIDEO SAVING OR HARDWARE.',23,741,DIM,.49)
def main():
    synth='--synthetic' in sys.argv
    check='--check' in sys.argv
    public='--demo' in sys.argv or check
    demo=synth or public
    win=(SAMPLE+(' / TEST' if check else '')) if demo else LIVE
    status_path=BASE/'results'/('stable_root_sample_status.txt' if demo else 'stable_root_live_status.txt')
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
    view=PalmView()
    cv2.namedWindow(win,cv2.WINDOW_NORMAL);cv2.resizeWindow(win,1440,770);cv2.setMouseCallback(win,view.mouse)
    canvas=np.full((770,1440,3),BG,np.uint8)
    text(canvas,'Opening synchronized 3D diagnostics...',21,34,(155,248,170),.72)
    cv2.imshow(win,canvas);cv2.waitKey(1)
    sims={s:FlexRootSway(s) for s in SIDES};filters={s:Filter(s) for s in SIDES};router=HandSelector()
    frames=None
    if public:
        frames=[gl.read_image(BASE/'assets'/f'{k}.jpg') for k in ['victory','thumbs_up','pointing_up']]
    for h in sims.values():
        h.renderer()
        h.render.close()
        h.render=mj.Renderer(h.m,height=362,width=448)
    knd='grip-sway';f=3;seq=0;freeze=False;driver=False;snap=None;baseline={};side='Right';status='OPENING';recorded=None;picture=None;last_pose=None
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
                    last_pose=points.copy()
                    ik=h.step(g,dt,points)
                    if ik!='OK':status='IK HOLD / '+ik
                    else:
                        rr=probe(filt,[r for r in chosen if r['side_raw']==side and r['side_score']>=.8],now,g,h)
                        assert rr is not None
                        pp=palm_pts(points,side)
                        assert np.allclose(pp[TIPS],rr['local'],atol=1e-6)
                        snap=dict(camera=(points-points[0])*1000,palm=pp*1000,
                            adjusted=rr['adjusted']*1000,clamped=rr['clamped']*1000,red=rr['sent']*1000,
                            actual=rr['actual']*1000,cut=rr['delta'][:,0],gap=rr['error_mm'])
                        # Index follows a model curve, not a Cartesian red target.
                        # Preserve the other three diagnostic rows exactly.
                        snap['red'][:]=np.nan
                        snap['gap'][:]=np.nan
                        recorded=seq
                        succeeded+=1
                        if demo and side not in baseline:baseline[side]=snap
            drawing(canvas,view,snap,baseline.get(side),f,seq,status,fps,
                'PUBLIC SAMPLE' if public else 'SYNTHETIC INPUT' if synth else 'LOCAL CAMERA',freeze,router,side,sims[side],picture,demo)
            cv2.imshow(win,canvas)
            key=cv2.waitKey(1)&255
            if key in (27,ord('q')):break
            if key in (49,50,51,52):f=key-49
            if key==ord(' '):
                freeze=not freeze
                if not freeze:last=now
            if key==ord('s') and snap is not None:baseline[side]=snap
            if key==ord('0'):view.reset()
            if key==ord('m'):view.mirror=not view.mirror
            if key in (ord('a'),ord('l'),ord('r')):
                router.set({'a':'Auto','l':'Left','r':'Right'}[chr(key)])
                freeze=False
            if key==ord('b') and not demo:
                driver=not driver;router.set('Auto');filters={s:Filter(s) for s in SIDES};baseline={};freeze=False
            if key==ord('u'):
                for m in sims.values():
                    m.thumb.sign*=-1.;m.thumb.ends=[None,None];m.thumb.calibration='ends reset after reversing'
                freeze=False
            if key==ord('i'):
                for m in sims.values():m.thumb.grip_sign*=-1.
                freeze=False
            if key in (ord('['),ord(']')) and last_pose is not None and snap is not None:
                try:sims[side].thumb.record_end(last_pose,key==ord(']'))
                except ValueError:pass
                freeze=False
            if key==ord('c') and last_pose is not None and snap is not None:
                try:sims[side].thumb.calibrate(last_pose)
                except ValueError:pass
                freeze=False
            n+=1;loops+=1
            if now-stamp>=1:
                fps=n/(now-stamp)
                state(f'visible=1 demo={demo} seq={seq} reconstruction_frames={succeeded} side={side} state={status} baseline={side in baseline} frozen={freeze} fps={fps:.1f} blank={blank} thumb_mode={knd}')
                n=0;stamp=now
            if check and loops>=36:
                assert succeeded>20 and snap is not None and recorded==seq
                assert snap['cut'][2]>50 and np.isnan(snap['red']).all() and picture is not None and np.std(canvas[142:400,38:441])>10
                cv2.imwrite(str(BASE/'results/stable_root_PUBLIC.png'),canvas)
                print('STABLE ROOT PASS:',succeeded,'frames, visible',cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE),'cut ring',snap['cut'][2],flush=True)
                break
    finally:
        if cap is not None:cap.release()
        for h in sims.values():h.close()
        cv2.destroyAllWindows();state(f'closed demo={demo} reconstructed_frames={succeeded}')
    return 0
if __name__=='__main__':sys.exit(main())
