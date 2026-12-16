from flexthumb import *
from target_audit import synthetic
from pair_hand import angle
def testing():
  for side in ['Right','Left']:
   h=FlexThumb(side);ref=FlexFour(side)
   z=np.array([[0.,1,0],[-1.,0,0],[0,0,1.]])
   for t in [0,30,60,90]:
    p=synthetic(side,t)['mp_world_xyz_m']
    s,_=h.thumb.read(p)
    assert np.allclose(s,h.thumb.read(p@z+[1.,.3,.6])[0],atol=1e-6)
    # Moving distal joints cannot change inward reading (CMC->MCP is fixed).
    pp=p.copy();pp[3:5]+=[.007,-.005,0]
    assert abs(h.thumb.inward_value(p)-h.thumb.inward_value(pp))<1e-7
   arr=[];amin=999;hold=0
   for ii in range(180):
    t=90*(1-np.cos(ii*np.pi/179))/2
    p=synthetic(side,t)['mp_world_xyz_m']
    a=p.copy()
    # Natural fist-style synthetic thumb: rotate its full axis inward, and
    # progressively bend both of its joints, each independently.
    yaw=t*.6*np.pi/180*(1 if side=='Left' else -1)
    Q=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1.]])
    a[2:5]=(a[2:5]-a[1])@Q+a[1]
    v=a[3]-a[2];a[3]+= np.sin(t*np.pi/180)*np.array([.0,-.010 if side=='Right' else .010,-.009])
    a[4]+= np.sin(t*np.pi/180)*np.array([.027,-.016 if side=='Right' else .016,-.015])
    e1=ref.step(True,1/30,a);e2=h.step(True,1/30,a)
    assert e1=='OK'
    if e2=='THUMB CLEARANCE HOLD':hold+=1
    else:assert e2=='OK',e2
    assert e2!='OK' or np.allclose(ref.joints()[:6],h.joints()[:6],atol=1e-7)
    amin=min(amin,clearance(h,h.pairs));arr.append([*palm_size(h),angle(h),*h.thumb_mix])
   assert amin>=1.0 and hold==0,(side,amin,hold)
   assert np.min(np.array(arr)[:,0])<np.array(arr)[0,0]-12,(side,arr[0],arr[-1])
   assert np.min(np.array(arr)[:,1])<np.array(arr)[0,1]-10,(side,arr[0],arr[-1])
   q=h.cfg.q.copy()
   assert h.step(None,.033)=='HOLD' and np.all(h.cfg.q==q)
   print(side,'start',np.round(arr[0],2),'end',np.round(arr[-1],2),'min clearance',round(amin,2),'no forced holds',flush=True)
if __name__=='__main__':testing()
