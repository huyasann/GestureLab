"""GestureLab + Pollen Robotics AmazingHand Enhanced. Local, simulation only."""
from hand_sim import *
from anatomical import canonical,display,annotate_sides,HandSelector
from target_audit import probe,synthetic
from target_panel import draw
import engine as gl
import cv2,ctypes,os,sys
WIN='GestureLab  /  V1 Target Diagnostics  /  SIM ONLY'
STATUS=BASE/'results'/'target_diag_status.txt'
def state(text):
    STATUS.write_text(time.strftime('%H:%M:%S')+' '+text,encoding='utf-8')
def put(img,text,x,y,color=(225,230,225),size=.56):
    cv2.putText(img,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
def main():
    # Never contend with the existing live viewer or another simulator.
    user=ctypes.windll.user32
    demo=any(a in sys.argv for a in ('--demo','--check','--synthetic'))
    synth='--synthetic' in sys.argv
    selected=2 if '--check' in sys.argv else 0
    for window in ([WIN] if demo else [WIN,'GestureLab   |   Live Camera','GestureLab  /  AmazingHand Enhanced  /  SIM ONLY','GestureLab  /  AmazingHand Enhanced v2  /  SIM ONLY','GestureLab  /  AmazingHand Enhanced V1  /  ANATOMICAL  /  SIM ONLY','GestureLab  /  AmazingHand Enhanced V2  /  ANATOMICAL  /  SIM ONLY']):
        if user.FindWindowW(None,window):
            user.MessageBoxW(0,'请先在旧窗口按 Q 退出再切换；本次没有打开摄像头。','GestureLab',64);return 4
    sides={k:Hand(k) for k in SIDES}
    filters={k:Filter(k) for k in SIDES}
    router=HandSelector();mirror=False;driver=False;side='Right'
    cv2.namedWindow(WIN,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN,1245,900)
    art=np.full((900,1245,3),(27,20,14),np.uint8)
    put(art,'Loading Enhanced simulation ...',70,310,(161,247,122),.9)
    cv2.imshow(WIN,art);cv2.waitKey(1)
    for sim in sides.values():
        sim.renderer();sim.cfg.update(sim.cfg.q.copy())
    state('opening')
    cap=None
    if not demo:
        cap=cv2.VideoCapture(0,cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap=cv2.VideoCapture(0,cv2.CAP_MSMF)
        if not cap.isOpened():
            state('camera unavailable');return 2
    else:
        samples=[gl.read_image(BASE/'assets'/(k+'.jpg')) for k in ['victory','pointing_up','thumbs_up','thumbs_down']]
        if synth:samples=[np.full_like(samples[0],34)]
    seq=0;error=None
    n=0;fps=0.;t=time.perf_counter();last=t;fails=0
    tracked=0;solved=0;small=0;candidate=None
    try:
        while cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)>=1:
            if demo:
                ok=True;frame=samples[(seq//60)%len(samples)]
                seq+=1
            else:ok,frame=cap.read()
            if not ok or frame is None:
                fails+=1;state('read failure '+str(fails))
                if fails>12:return 3
                if cv2.waitKey(80) in (27,ord('q')):break
                continue
            fails=0
            frame=canonical(frame,driver)
            data=gl.run(frame,'gesture') if not synth else {'targets':[]}
            now=time.perf_counter();dt=now-last;last=now
            rows=data['targets'] if not synth else [synthetic('Right' if (seq//180)%2==0 else 'Left',float(40*(1-np.cos((seq%180)/179*2*np.pi))))]
            side,chosen,changed=router.choose(rows)
            filt=filters[side];sim=sides[side]
            if changed:filt.reset()
            goal,status=filt.feed(chosen,now)
            if not chosen and rows:status='WAIT / VERIFY SIDE'
            if goal is not None:
                tracked+=1
                result=sim.step(goal,dt)
                if result=='OK':
                    solved+=1
                    error=1000*np.linalg.norm(sim.tips()-goal,axis=1)
                else:status='IK HOLD / '+result
            if status!='TRACKING':error=None
            out=annotate_sides(gl.annotate(frame,data),rows,mirror) if not synth else frame.copy()
            if synth:put(out,'SYNTHETIC MOTION  /  NO CAMERA',30,60,(195,248,121),.65)
            canvas=art.copy();canvas[:]=(27,20,14)
            hh,ww=out.shape[:2];s=min(600/ww,450/hh)
            out=cv2.resize(out,(round(s*ww),round(s*hh)))
            a=(600-out.shape[1])//2;b=(450-out.shape[0])//2
            canvas[76+b:76+b+out.shape[0],14+a:14+a+out.shape[1]]=out
            canvas[76:526,634:1134]=display(cv2.cvtColor(sim.view(),cv2.COLOR_RGB2BGR),mirror)
            accent=(178,246,106)
            put(canvas,'ANATOMICAL   /   '+('MIRROR VIEW' if mirror else 'DIRECT VIEW')+('   /   FLIPPED INPUT' if driver else '')+('   /   SAMPLE' if demo else ''),18,27,accent,.61)
            put(canvas,'AH ENHANCED V1    /    '+side.upper()+' MODEL   /   SIM',633,27,accent,.60)
            put(canvas,f'{fps:.1f} fps    {router.mode}   /   {status}',18,57)
            info='IK max residual: %.1f mm'%error.max() if error is not None else 'No serial'
            put(canvas,'MuJoCo + Mink    /    '+info,633,57)
            labels=['INDEX','MIDDLE','RING','THUMB']
            for i,(label,q) in enumerate(zip(labels,np.degrees(sim.joints()).reshape(4,2))):
                x=735+i*120
                curl=''
                put(canvas,label+curl,x,553,accent,.43)
                put(canvas,f'{q[0]:+.1f}/{q[1]:+.1f}deg',x,575,size=.39)
            diag=probe(filt,chosen,now,goal,sim) if status=='TRACKING' else None
            draw(canvas[598:897],diag,selected)
            put(canvas,'A auto  R/L lock  C calibrate  M view mirror  B driver flip  0 reset  Q quit',18,575,(246,216,167),.53)
            if cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)<1:break
            cv2.imshow(WIN,canvas)
            key=cv2.waitKey(1)&255
            if '--check' in sys.argv and seq>=36:
                print('DEMO_OK',tracked,solved,'visible',cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE),'residual',error)
                if not solved or diag is None or not np.any(diag['delta']>.05):raise RuntimeError('audit not shown')
                cv2.imwrite(str(BASE/'results'/'target_diag_PUBLIC.png'),canvas)
                break
            n+=1
            if now-t>=1:
                fps=n/(now-t);n=0;t=now
                state(f'visible={cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)} backend={cap.getBackendName() if cap is not None else "SAMPLE"} input={ww}x{hh} fps={fps:.1f} found={len(rows)} model={side} view_mirror={mirror} driver_flip={driver} state={status} tracked_frames={tracked} solved_frames={solved} blank={bool(frame.std()<2)}')
            k=chr(key).lower()
            if key==27 or k=='q':break
            if k in 'arl':router.set({'r':'Right','l':'Left','a':'Auto'}[k])
            if k in ('1','2','3','4'):selected=int(k)-1
            if k=='m':mirror=not mirror
            if k=='b':
                driver=not driver;router.set('Auto')
                filters={k:Filter(k) for k in SIDES}
            if k=='c':filt.calibrate()
            if k=='0':
                sim.reset();sim.cfg.update(sim.cfg.q.copy());filters[side]=Filter(side)
        state(f'closed, tracked={tracked} solved={solved}')
    finally:
        if cap is not None:cap.release()
        cv2.destroyAllWindows()
        for sim in sides.values():sim.close()
if __name__=='__main__':sys.exit(main())
