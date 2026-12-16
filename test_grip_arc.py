import numpy as np
from flex_grip_arc import GripArcObserver,FlexGripArc
from flex_grip_sway import GripSwayObserver,SWAY_NEUTRAL
from hand_sim import SIDES
from test_grip_sway import sample
from flex4 import FlexFour
from flexthumb import palm_size,clearance
from pair_hand import angle,closure
from math import radians
Q=np.array([[0,1.,0],[-1.,0,0],[0,0,1.]])
def folded(s,g,e0=8.):
 p=sample(s,0,0)
 o=GripSwayObserver(s);_,z,y,x,u=o.axes(p)
 for j,e in enumerate([e0,e0+g,e0+g],2):
  r=e*np.pi/180
  p[j]=p[j-1]+.031*(np.cos(r)*y+np.sin(r)*z)
 return p
def audit():
 for s in SIDES:
    h=FlexGripArc(s);r=FlexFour(s)
    old=GripSwayObserver(s)
    p=folded(s,0)
    h.thumb.calibrate(p);old.calibrate(p)
    trace=[]
    for strength in [0,25,50,82,102,132,152,175,180,152,90,25,0]:
        p=folded(s,strength)
        want,raw=h.thumb.read(p)
        before,_=old.read(p)
        # Raw 180° antiparallel is a deliberately extreme synthetic stress.
        if strength not in (180,):assert np.allclose(want,h.thumb.read(p@Q+.5)[0],atol=1e-6)
        for _ in range(55):
            q=r.step(True,1/30,p)
            k=h.step(True,1/30,p)
            assert q=='OK' and k=='OK',(s,strength,k)
            assert np.array_equal(h.joints()[:6],r.joints()[:6])
            assert closure(h)<.15 and clearance(h,h.pairs)>1.
        trace.append([strength,round(before[0]*100),round(h.thumb_mix[0]*100),h.thumb_status])
    assert trace[0][2] == trace[-1][2] == 0
    assert all(z[2]>=99 for z in trace[2:11]),trace
    assert trace[8][1]==0
    print(s,'[bend angle, old%, new%, state]',trace,flush=True)
    for g,b in [(0,34),(0,-34),(50,0),(50,34),(50,-34)]:
        h.reset()
        h.thumb.calibrate(sample(s,0,0))
        q=sample(s,g,b,65)
        for j in range(75):
            state=h.step(True,.033,q);assert state=='OK',state
        cmd,raw=h.thumb.read(q)
        if g==0:assert h.thumb_mix[0]<1e-6
        if g!=0:assert h.thumb_mix[0]>.95
        if not b:assert abs(h.sway())<1e-5
        else:assert h.sway()*b>30.
    # An unusable angle or missing hands holds instead of clearing.
    q=h.cfg.q.copy();assert h.step(None,.03)=='HOLD' and np.array_equal(q,h.cfg.q)
    z=h.thumb_mix.copy();p[2]=p[1]
    assert h.step(True,.03,p)=='OK';assert np.array_equal(z,h.thumb_mix)
    print(s,'sway-only, coupled, hold and invalid passed',flush=True)
if __name__=='__main__':audit()
