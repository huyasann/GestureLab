"""GestureLab + Pollen Robotics AmazingHand Enhanced. Local, simulation only."""
from hand_sim import *
import engine as gl
import cv2,ctypes,os,sys
WIN='GestureLab  /  AmazingHand Enhanced  /  SIM ONLY'
STATUS=BASE/'results'/'simulation_status.txt'
def state(text):
    STATUS.write_text(time.strftime('%H:%M:%S')+' '+text,encoding='utf-8')
def put(img,text,x,y,color=(225,230,225),size=.56):
    cv2.putText(img,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
def main():
    # Never contend with the existing live viewer or another simulator.
    user=ctypes.windll.user32
    for window in ['GestureLab   |   Live Camera',WIN]:
        if user.FindWindowW(None,window):
            print('Another GestureLab camera window is already open. Close it first.');return 4
    sides={k:Hand(k) for k in SIDES}
    filters={k:Filter(k) for k in SIDES}
    mode='Auto';side='Right'
    cv2.namedWindow(WIN,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN,1150,660)
    art=np.full((660,1150,3),(27,20,14),np.uint8)
    put(art,'Loading Enhanced simulation ...',70,310,(161,247,122),.9)
    cv2.imshow(WIN,art);cv2.waitKey(1)
    for sim in sides.values():
        sim.renderer();sim.cfg.update(sim.cfg.q.copy())
    state('opening')
    cap=cv2.VideoCapture(0,cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap=cv2.VideoCapture(0,cv2.CAP_MSMF)
    if not cap.isOpened():
        state('camera unavailable');return 2
    n=0;fps=0.;t=time.perf_counter();last=t;fails=0
    tracked=0;solved=0;small=0;candidate=None
    try:
        while cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)>=1:
            ok,frame=cap.read()
            if not ok or frame is None:
                fails+=1;state('read failure '+str(fails))
                if fails>12:return 3
                if cv2.waitKey(80) in (27,ord('q')):break
                continue
            fails=0;frame=cv2.flip(frame,1)
            data=gl.run(frame,'gesture')
            now=time.perf_counter();dt=now-last;last=now
            rows=data['targets']
            present=[r['side_raw'] for r in rows if r['side_score']>=.80 and r['side_raw'] in SIDES]
            if mode=='Auto':
                if len(present)==1 and side!=present[0]:
                    if candidate==present[0]:small+=1
                    else:small=1;candidate=present[0]
                    if small>=4:
                        side=present[0];small=0;filters[side].reset()
                else:small=0
            else:side=mode
            filt=filters[side];sim=sides[side]
            goal,status=filt.feed(rows,now)
            if goal is not None:
                tracked+=1
                result=sim.step(goal,dt)
                if result=='OK':solved+=1
                else:status='IK HOLD / '+result
            out=gl.annotate(frame,data)
            canvas=art.copy();canvas[:]=(27,20,14)
            hh,ww=out.shape[:2];s=min(600/ww,450/hh)
            out=cv2.resize(out,(round(s*ww),round(s*hh)))
            a=(600-out.shape[1])//2;b=(450-out.shape[0])//2
            canvas[76+b:76+b+out.shape[0],14+a:14+a+out.shape[1]]=out
            canvas[76:526,634:1134]=cv2.cvtColor(sim.view(),cv2.COLOR_RGB2BGR)
            accent=(178,246,106)
            put(canvas,'MEDIAPIPE    /    21 LANDMARKS',18,27,accent,.65)
            put(canvas,'AMAZINGHAND ENHANCED    /    SIM ONLY',633,27,accent,.65)
            put(canvas,f'{fps:.1f} fps    {mode}  >  {side} hand    {status}',18,57)
            put(canvas,'MuJoCo + Mink    /    STS3032 model    /    No serial',633,57)
            labels=['INDEX','MIDDLE','RING','THUMB']
            for i,(label,q) in enumerate(zip(labels,np.degrees(sim.joints()).reshape(4,2))):
                x=18+i*281
                put(canvas,label,x,555,accent,.52)
                put(canvas,f'{q[0]:+.1f} / {q[1]:+.1f} deg',x,580)
            put(canvas,'A auto    R right    L left    C calibrate with open palm    0 reset    Q / Esc quit',18,622,(246,216,167),.65)
            put(canvas,'Tracking lost: simulated pose freezes. These are model angles, not device commands.',18,647,(159,155,139),.47)
            if cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)<1:break
            cv2.imshow(WIN,canvas)
            key=cv2.waitKey(1)&255
            n+=1
            if now-t>=1:
                fps=n/(now-t);n=0;t=now
                state(f'visible={cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)} backend={cap.getBackendName()} input={ww}x{hh} fps={fps:.1f} found={len(rows)} state={status} tracked_frames={tracked} solved_frames={solved} blank={bool(frame.std()<2)}')
            k=chr(key).lower()
            if key==27 or k=='q':break
            if k in 'arl':mode={'r':'Right','l':'Left','a':'Auto'}[k]
            if k=='c':filt.calibrate()
            if k=='0':
                sim.reset();sim.cfg.update(sim.cfg.q.copy());filters[side]=Filter(side)
        state(f'closed, tracked={tracked} solved={solved}')
    finally:
        cap.release();cv2.destroyAllWindows()
        for sim in sides.values():sim.close()
if __name__=='__main__':sys.exit(main())
