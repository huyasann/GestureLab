"""Live local hand overlay; no frame export or video storage."""
import os,sys,time,ctypes
from pathlib import Path
import cv2,numpy as np
import engine as gl
win='GestureLab   |   Live Camera'
status=gl.OUT/'live_status.txt'
def state(line):
    status.write_text(time.strftime('%H:%M:%S')+' '+line,encoding='utf-8')
def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--camera',type=int,default=0);p.add_argument('--backend',choices=['dshow','msmf'],default='dshow')
    a=p.parse_args()
    cv2.namedWindow(win,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win,1000,640)
    loading=np.zeros((490,800,3),np.uint8)
    cv2.putText(loading,'Opening local camera ...',(90,235),cv2.FONT_HERSHEY_SIMPLEX,1.15,(164,248,145),2,cv2.LINE_AA)
    cv2.imshow(win,loading);cv2.waitKey(20)
    state('opening')
    cap=cv2.VideoCapture(a.camera,cv2.CAP_DSHOW if a.backend=='dshow' else cv2.CAP_MSMF)
    if not cap.isOpened():
        cap.release()
        cap=cv2.VideoCapture(a.camera,cv2.CAP_MSMF if a.backend=='dshow' else cv2.CAP_DSHOW)
    if not cap.isOpened():
        state('camera unavailable');cv2.destroyAllWindows();return 2
    mode='gesture';n=0;fps=0.;t=time.monotonic();fails=0;mirror=True
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,960);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,540)
        while cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)>=1:
            ok,frame=cap.read()
            if not ok or frame is None:
                fails+=1;state('read failure '+str(fails))
                if fails>12:return 3
                if cv2.waitKey(80) in (27,ord('q')):break
                continue
            fails=0
            if mirror:frame=cv2.flip(frame,1)
            h,w=frame.shape[:2]
            data=gl.run(frame,mode)
            out=gl.annotate(frame,data);r=data['targets']
            if w<900:
                out=cv2.resize(out,(960,round(h*960/w)))
            text='   '.join(f"{x['gesture']} {x['gesture_score']:.0%}" for x in r if 'gesture' in x)
            h,w=out.shape[:2]
            pad=cv2.copyMakeBorder(out,50,40,0,0,cv2.BORDER_CONSTANT,value=(28,23,15))
            label=('MediaPipe' if mode=='gesture' else 'RTMPose Hand')+f"    {fps:.1f} fps    {len(r)} hand(s)    "+text[:55]
            cv2.putText(pad,label,(18,33),cv2.FONT_HERSHEY_SIMPLEX,.67,(170,249,137),2,cv2.LINE_AA)
            cv2.putText(pad,"1  MediaPipe     2  RTMPose Hand     M  Mirror     Q / Esc  Stop camera",(18,h+77),cv2.FONT_HERSHEY_SIMPLEX,.60,(240,232,222),1,cv2.LINE_AA)
            if cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:break
            cv2.imshow(win,pad)
            key=cv2.waitKey(1)&255
            n+=1
            now=time.monotonic()
            if now-t>=1:
                fps=n/(now-t);n=0;t=now
                state(f'visible={cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)} backend={cap.getBackendName()} model={mode} input={frame.shape[1]}x{frame.shape[0]} fps={fps:.1f} hands={len(r)} frame_nonblank={bool(frame.std()>2)}')
            if key in (27,ord('q'),ord('Q')):break
            if key==ord('1'):mode='gesture'
            if key==ord('2'):mode='rtm'
            if key in (ord('m'),ord('M')):mirror=not mirror
        state('closed')
    finally:
        cap.release();cv2.destroyAllWindows()
if __name__=='__main__':sys.exit(main())
