from flex_grip_sway import *
from hand_sim import SIDES
from flex4 import FlexFour
from target_audit import synthetic
from pair_hand import angle,closure
def sample(s,g,b,lg=None):
    p=synthetic(s,0 if lg is None else lg)['mp_world_xyz_m'].copy()
    ob=GripSwayObserver(s)
    _,z,y,x,_=ob.axes(p)
    yaw=np.radians(b)
    horiz=y*np.cos(yaw)-x*np.sin(yaw)
    for idx,el in enumerate([8,8+.85*g,8+1.32*g],2):
        e=np.radians(el)
        shift=(horiz*np.cos(e)+z*np.sin(e))*.031
        p[idx]=p[idx-1]+shift
    return p
def run():
 for side in SIDES:
    h=FlexGripSway(side);ref=FlexFour(side)
    h.thumb.calibrate(sample(side,0,0))
    vals={}
    Q=np.array([[0,1.,0],[-1.,0,0],[0,0,1.]])
    lo=999.;coll=0
    for g,b in [(0,0),(50,0),(0,34),(0,-34),(50,34),(50,-34)]:
        h.reset();ref.reset()
        keys=sample(side,g,b)
        cmd,raw=h.thumb.read(keys)
        assert np.allclose(cmd,h.thumb.read(keys@Q+[.3,.4,-.1])[0],atol=1e-6)
        for j in range(90):
            # move three original fingers too, to test when tightly closed.
            p=sample(side,g,b,90*j/89)
            r=h.step(True,1/30,p); q=ref.step(True,1/30,p)
            assert r=='OK' and q=='OK',(side,g,b,r,q)
            assert np.array_equal(h.joints()[:6],ref.joints()[:6])
            assert closure(h)<.15
            lo=min(lo,clearance(h,h.pairs))
            assert clearance(h,h.pairs)>1.
        out=np.array([angle(h),h.tips()[3,1]*1000*(1 if side=='Right' else -1),*palm_size(h)])
        vals[g,b]=out
        print(side,(g,b),'obs',raw.round(2).tolist(),'actual',out.round(2).tolist(),'channels',h.thumb_mix.round(2),flush=True)
    grip=vals[50,0]-vals[0,0]
    sway=vals[0,34]-vals[0,0]
    assert grip[0]>15 and abs(grip[1])<1. and grip[2]<-10 and grip[3]<-8,grip
    assert sway[1]<-14 and abs(sway[0])<1.,sway
    assert vals[50,34][0]>vals[0,34][0]+13.
    q=h.cfg.q.copy(); assert h.step(None,.03)=='HOLD' and np.array_equal(q,h.cfg.q)
    print(side,'min clearance',lo,flush=True)
if __name__=='__main__':run()
