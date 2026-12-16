import numpy as np
from flex_sway_root import RootSway,FlexRootSway
from flex_thumb_natural import NaturalThumb,FlexThumbNatural
from test_thumb_natural import sample,pose
from hand_sim import SIDES
from flexthumb import clearance
from pair_hand import closure
from flex_grip_sway import SWAY_NEUTRAL

def trouble(side,t,root=None,dip=True):
 p=sample(side,0,0).copy()
 o=NaturalThumb(side)
 _,z,y,x,_=o.axes(p)
 root=-45*t if root is None else root
 off=105*np.sin(np.pi*t)**1.4
 el=105*np.sin(np.pi*t)**4 if dip else 0.
 pts=np.array([[root,8],[root+off,8+el],[root+1.12*off,8+el*1.04]])
 for j,(a,e) in enumerate(np.radians(pts),2):
    p[j]=p[j-1]+.03*(np.cos(e)*(y*np.cos(a)-x*np.sin(a))+z*np.sin(e))
 return p
def unobs(side):
 p=sample(side,0,0)
 o=NaturalThumb(side);_,z,y,x,_=o.axes(p)
 p[2]=p[1]+.029*(z*.977+y*.213)
 p[3]=p[2]+.029*(z*.7+y*.714)
 p[4]=p[3]+.031*(z*.4+y*.916)
 return p
def percent(q):
    x=q[1];return 100.*(x-SWAY_NEUTRAL)/((1-SWAY_NEUTRAL) if x>=SWAY_NEUTRAL else SWAY_NEUTRAL)
Q=np.array([[0,0,1.],[0,1.,0],[-1.,0,0]])
for side in SIDES:
 old=NaturalThumb(side);new=RootSway(side);
 zero=trouble(side,0)
 for o in [old,new]:
    o.calibrate(zero)
    assert o.record_end(sample(side,0,-45),False)
    assert o.record_end(sample(side,0,22),True)
 oldseq=[];newseq=[]
 for t in np.linspace(0,1,41):
    p=trouble(side,t)
    a,b=old.read(p);c,d=new.read(p)
    assert abs(a[0]-c[0])<1e-7
    assert np.allclose(c,new.read(p@Q*1.15+[.22,.91,.43])[0],atol=1e-6)
    oldseq.append(percent(a));newseq.append(percent(c))
 assert max(oldseq)>20 and newseq[-1]<-99 and max(newseq)<.01 and max(np.diff(newseq))<.001
 for angle in [22.,-25.,10.,0.]:
    a,_=new.read(trouble(side,0.,angle))
    assert percent(a)*angle>=0 and (not angle or abs(percent(a))>20)
 a,_=new.read(trouble(side,0.,15.))
 q,r=new.read(unobs(side))
 assert not new.root_valid
 assert abs(percent(q)-percent(a))<1e-5
 assert new.read(sample(side,50,0))[0][0]>.90
 assert abs(percent(new.read(sample(side,50,0))[0]))<.01
 assert new.read(pose(side,'near-root'))[0][0]>.90
 assert percent(new.read(sample(side,0,-30))[0])<-50
 assert new.read(sample(side,0,-30))[0][0]<.01
 h=FlexRootSway(side); oldm=FlexThumbNatural(side)
 for o in (h.thumb,oldm.thumb):
    o.calibrate(zero);o.record_end(sample(side,0,-45),False);o.record_end(sample(side,0,22),True)
 for j,t in enumerate(np.linspace(0,1,96)):
    p=trouble(side,t)
    for mod in [h,oldm]:
        assert mod.step(True,1/30,p)=='OK'
    assert clearance(h,h.pairs)>=1 and closure(h)<.15
    assert np.array_equal(h.joints()[:6],oldm.joints()[:6])
    assert abs(h.thumb_mix[0]-oldm.thumb_mix[0])<.12
 saved=h.cfg.q.copy();assert h.step(None,.033)=='HOLD' and np.array_equal(h.cfg.q,saved)
 print(side,'old mid+%.0f then %.0f, new %s : pure grip, reverse, hidden root hold, mirrored geometry OK'%(max(oldseq),oldseq[-1],str(np.round(newseq[::8],1).tolist())),flush=True)
