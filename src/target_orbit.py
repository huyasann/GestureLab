"""Orbitable view of V1's actual synthetic data. Local rendering, no camera."""
from hand_sim import BASE, Hand, SIDES, Filter, mj
from target_audit import synthetic
from target_panel import text
import ctypes,time,sys,math,cv2,json
import numpy as np
WIN='GestureLab  /  V1 Red Target 3D Axes  /  SIM ONLY'
BG=(26,21,18)
OUT=BASE/'results'
RED=(115,125,254); TIP=(130,246,141); OTHER=(173,183,192)
COLS=[(94,128,253),(154,230,123),(238,175,119)]
class View:
    def __init__(self):
        self.reset()
        self.anchor=None
    def reset(self):
        self.az=-42.;self.el=24.;self.zoom=1.
    def mouse(self,event,x,y,flags,_data):
        if event==cv2.EVENT_LBUTTONDOWN:
            self.anchor=(x,y) if y<570 else None
        elif event==cv2.EVENT_LBUTTONUP:
            self.anchor=None
        elif event==cv2.EVENT_MOUSEMOVE and self.anchor is not None:
            xx,yy=self.anchor
            self.az=(self.az+(x-xx)*.45+180)%360-180
            self.el=float(np.clip(self.el+(y-yy)*.45,-85,85))
            self.anchor=(x,y)
        elif event==cv2.EVENT_MOUSEWHEEL and y<570:
            delta=int(np.int16((int(flags)>>16)&0xffff)) if ((int(flags)>>16)&0xffff)<32768 else ((int(flags)>>16)&0xffff)-65536
            self.zoom=float(np.clip(self.zoom*(1.15 if delta>0 else 1/1.15),.5,2.3))
        elif event==cv2.EVENT_LBUTTONDBLCLK:
            self.reset()
    def projection(self,cx,cy):
        a,e=np.radians([self.az,self.el])
        across=np.array([-np.sin(a),np.cos(a),0.])
        up=np.array([-np.cos(a)*np.sin(e),-np.sin(a)*np.sin(e),np.cos(e)])
        def proj(points):
            v=np.asarray(points)-[0,0,84]
            return np.rint(np.stack([cx+(v@across)*1.75*self.zoom,cy-(v@up)*1.75*self.zoom],axis=-1)).astype(np.int32)
        return proj
def source(side):
    f=Filter(side);h=Hand(side);g=[];p=[];q=[]
    for i in range(180):
        u=(1-np.cos(np.pi*i/179))/2
        goal,status=f.feed([synthetic(side,float(80*u))],i/30)
        if goal is None:
            g.append(h.zero.copy()*1000);p.append(h.zero.copy()*1000);q.append(h.d.qpos.copy());continue
        if h.step(goal,1/30)!='OK':raise RuntimeError(status)
        g.append(goal*1000);p.append(h.tips()*1000);q.append(h.d.qpos.copy())
    h.close()
    return np.asarray(g[2:]),np.asarray(p[2:]),np.asarray(q[2:])
def step_path(canvas,proj,ps,col,current):
    m=proj(ps)
    cv2.polylines(canvas,[m],False,col,2,cv2.LINE_AA)
    cv2.circle(canvas,tuple(m[0]),5,col,1,cv2.LINE_AA)
    cv2.circle(canvas,tuple(m[-1]),5,col,-1,cv2.LINE_AA)
    cv2.circle(canvas,tuple(m[current]),9,col,2,cv2.LINE_AA)
def render_plot(panel,v,g,p,idx):
    panel[:]=(39,29,23)
    cv2.rectangle(panel,(0,0),(panel.shape[1]-1,panel.shape[0]-1),(79,60,48),1)
    proj=v.projection(panel.shape[1]//2,panel.shape[0]//2+28)
    def line(a,b,c,w=1):
        aa,bb=proj([a,b]);cv2.line(panel,tuple(aa),tuple(bb),c,w,cv2.LINE_AA)
    def s(xyz,label,c,pos=(0,0)):
        x,y=proj(xyz)+pos
        if 2<x<panel.shape[1]-48 and 16<y<panel.shape[0]-2:text(panel,label,x,y,c,.44)
    for v0 in range(-100,101,25):
        line([v0,-100,0],[v0,100,0],(61,49,44))
        line([-100,v0,0],[100,v0,0],(61,49,44))
    for j,L in enumerate('XYZ'):
        e=np.eye(3)[j]
        line(-100*e if j<2 else np.zeros(3),e*(115 if j<2 else 200),COLS[j],2)
        for q in (0,50,100) if j<2 else (0,50,100,150,200):
            if j or q:s(e*q,str(q),COLS[j],(3,-4))
        s(e*(120 if j<2 else 210),'+'+L,COLS[j],(3,-4))
    step_path(panel,proj,g,RED,idx)
    step_path(panel,proj,p,TIP,idx)
    a,b=proj([g[idx],p[idx]])
    cv2.line(panel,tuple(a),tuple(b),(220,221,213),1,cv2.LINE_AA)
    text(panel,'3D WRIST AXES (mm)     RED: SENT TO IK    GREEN: ACTUAL',14,28,(216,234,236),.54)
    text(panel,'Hollow: open   |   Solid: bent  |  Ring: now',14,panel.shape[0]-17,(197,198,188),.48)
def render_channels(panel,g,p,idx):
    x0,y0,w,h=54,20,1100,143
    panel[:]=(37,28,22)
    for k in range(3):
        xa=x0+k*381
        text(panel,'XYZ'[k]+'  mm',xa+6,y0+12,COLS[k],.5)
        y=y0+25
        low=min(float(g[:,k].min()),float(p[:,k].min()))
        high=max(float(g[:,k].max()),float(p[:,k].max()))
        lo=math.floor(low/25)*25;hi=max(lo+25,math.ceil(high/25)*25)
        def proj(seq):return np.stack([np.linspace(xa,xa+320,len(seq)),y+93-93*(seq-lo)/(hi-lo)],axis=-1).astype(np.int32)
        for yy in np.linspace(y,y+93,3,dtype=int):cv2.line(panel,(xa,yy),(xa+320,yy),(72,59,51),1,cv2.LINE_AA)
        text(panel,str(hi),xa-38,y+4,OTHER,.40);text(panel,str(lo),xa-38,y+96,OTHER,.40)
        for seq,c in [(g,RED),(p,TIP)]:
            v=proj(seq[:,k]);cv2.polylines(panel,[v],False,c,2,cv2.LINE_AA)
            cv2.circle(panel,tuple(v[idx]),4,c,-1,cv2.LINE_AA)
        text(panel,'Open  >  Bent    ^ Red span %.1f mm'%np.ptp(g[:,k]),xa,y+116,(183,191,190),.45)
def screen():
    check='--check' in sys.argv
    window=WIN+(' / TEST' if check else '')
    u=ctypes.windll.user32
    if u.FindWindowW(None,window):return 4
    view=View()
    cv2.namedWindow(window,cv2.WINDOW_NORMAL);cv2.resizeWindow(window,1240,760)
    cv2.setMouseCallback(window,view.mouse)
    buf=np.full((760,1240,3),BG,np.uint8)
    text(buf,'Loading official model and the same V1 synthetic tracking...',30,90,(151,245,146),.65)
    cv2.imshow(window,buf);cv2.waitKey(1)
    hs={s:Hand(s) for s in SIDES}
    for h in hs.values():h.renderer()
    sources={s:source(s) for s in SIDES}
    side='Right';finger=2;frozen=False;i=25;t=time.perf_counter();count=0
    changed=False
    while cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)>=1:
        now=time.perf_counter()
        pos=0.5-0.5*np.cos((now-t)*np.pi/4)
        G,P,Q=sources[side]
        if not frozen:i=round(pos*(len(G)-1))
        H=hs[side]
        H.cfg.update(Q[i])
        for f in range(4):H.d.mocap_pos[H.m.body(f'finger{f+1}_target').mocapid[0]]=G[i,f]/1000
        assert np.allclose(H.tips()*1000,P[i],atol=.01)
        # The 3D axes use the true mm data. Model view orbits with the same mouse.
        H.cam.azimuth=view.az+180;H.cam.elevation=-view.el;H.cam.distance=.32/view.zoom
        buf[:]=BG
        pc=buf[66:516,20:520];pc[:]=cv2.cvtColor(H.view(),cv2.COLOR_RGB2BGR)
        selection=['INDEX','MIDDLE','RING','THUMB'][finger]
        text(buf,f'V1   /   RED TARGET: {side.upper()} {selection}   /   SYNTHETIC SIM ONLY',19,33,(155,245,166),.70)
        text(buf,'Left-drag rotate  /  wheel zoom  /  double-click or 0 reset',620,56,(199,205,211),.52)
        text(buf,f'Actual Render Orbit {view.az:+.0f} / {view.el:+.0f} deg   Zoom {view.zoom:.2f}x',21,541,OTHER,.49)
        render_plot(buf[66:544,545:1220],view,G[:,finger],P[:,finger],i)
        render_channels(buf[555:737],G[:,finger],P[:,finger],i)
        text(buf,'1-4 select finger    R/L select side    Space pause    0 reset    Q/Esc close    NO CAMERA',21,748,(213,218,180),.47)
        cv2.imshow(window,buf)
        k=cv2.waitKey(1)&255
        if k in (27,ord('q')):break
        if k in (49,50,51,52):finger=k-49
        if k==ord('r'):side='Right'
        if k==ord('l'):side='Left'
        if k==ord(' '):frozen=not frozen
        if k==ord('0'):view.reset()
        count+=1
        if count%25==0 and not check:
            (OUT/'orbit_status.txt').write_text(f"{time.strftime('%H:%M:%S')} visible=1 frames={count} side={side} finger={finger+1} az={view.az:.2f} el={view.el:.2f} zoom={view.zoom:.3f} camera=false red_span_mm={np.ptp(G[:,finger],axis=0).round(2).tolist()}",encoding='utf-8')
        if check and count in (3,19):
            # Post real Windows mouse events to *this test window's* HighGUI child.
            # Never moves the desktop pointer or sends input to user windows.
            from ctypes import wintypes
            hwnd=u.FindWindowW(None,window)
            targets=[]
            T=ctypes.WINFUNCTYPE(wintypes.BOOL,wintypes.HWND,wintypes.LPARAM)
            @T
            def cb(child,parameter):
                name=ctypes.create_unicode_buffer(256)
                u.GetClassNameW(child,name,256)
                if name.value=='HighGUI class':targets.append(child)
                return 1
            u.EnumChildWindows(hwnd,cb,0)
            assert targets,'Cannot find HighGUI child'
            w=targets[0]
            pack=lambda x,y: (y<<16)|x
            if count==3:
                u.PostMessageW(w,0x0201,1,pack(544,285))
                u.PostMessageW(w,0x0200,1,pack(654,325))
                u.PostMessageW(w,0x0202,0,pack(654,325))
                pt=wintypes.POINT(542,282)
                u.ClientToScreen(w,ctypes.byref(pt))
                u.PostMessageW(w,0x020A,120<<16,pack(pt.x,pt.y))
            else:
                changed=abs(view.az+42.)>5 and abs(view.el-24.)>2 and view.zoom>1.
                print('MOUSE',view.az,view.el,view.zoom,flush=True)
                u.PostMessageW(w,0x0203,1,pack(544,285))
                u.PostMessageW(w,0x0202,0,pack(544,285))
        if check and count==38:
            assert np.ptp(G[:,2,0])>1 and np.ptp(G[:,2,2])>70
            assert changed, 'Mouse messages did not change orbit + zoom'
            assert view.az==-42. and view.el==24. and view.zoom==1., 'Reset failed'
            print('ORBIT VIEW VERIFIED: Windows mouse drag, wheel, double-click; mm data matches hand.*',flush=True)
            cv2.imwrite(str(OUT/'orbit_SYNTHETIC.png'),buf)
            break
    for h in hs.values():h.close()
    cv2.destroyAllWindows()
    return 0
if __name__=='__main__':sys.exit(screen())
