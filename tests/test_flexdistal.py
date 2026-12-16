from flexdistal import *
from flex4 import FlexFour
from target_audit import synthetic
def sample(s,l0,l1,base=0.):
    p=synthetic(s,0)['mp_world_xyz_m'].copy()
    z=unit(p[9]-p[0])
    across=unit(p[5]-p[0]-(p[5]-p[0])@z*z)
    for i,l in enumerate([base,l0,l1],2):
        a=np.radians(l)
        p[i]=p[i-1]+.030*(np.cos(a)*across+np.sin(a)*z)
    return p
for s in SIDES:
 r=FlexDistal(s);ref=FlexFour(s)
 q=np.array([[0.,1,0],[-1.,0,0],[0,0,1.]])
 r.thumb.calibrate(sample(s,0,0))
 poses={}
 for label,a,b,c in [('start',0,0,0),('lift-distal',30,30,0),('dip-distal',-30,-30,0),('root-only',0,0,55),('tip-only',0,35,0),('middle-only',34,0,0)]:
    p=sample(s,a,b,c)
    target,_=r.thumb.read(p)
    assert np.allclose(target,r.thumb.read(p@q+np.array([.4,.2,-.3]))[0],atol=1e-7)
    for _ in range(65):
        assert ref.step(True,.033,p)=='OK'
        rs=r.step(True,.033,p)
        assert rs=='OK',(rs,s,label)
        assert np.allclose(r.joints()[:6],ref.joints()[:6],atol=1e-7)
        assert clearance(r,r.pairs)>1.
    tip=r.tips()[3].copy()*1000;poses[label]=tip
    print(s,label,'inward %',round(r.level()*100,1),'XYZ mm',tip.round(1),'clearance mm',round(clearance(r,r.pairs),2),flush=True)
 before,after,low,root=(poses[k] for k in ['start','lift-distal','dip-distal','root-only'])
 assert abs(before[1])-abs(after[1])>14.
 assert abs(low[1])-abs(before[1])>7.
 assert abs(after[2]-before[2])<3. and abs(low[2]-before[2])<3.
 assert np.linalg.norm(root-before)<.02
 r.thumb.sign=-1
 assert r.thumb.read(sample(s,30,30))[0][1]<NEUTRAL
 last=r.cfg.q.copy();assert r.step(None,.03)=='HOLD' and np.array_equal(last,r.cfg.q)
