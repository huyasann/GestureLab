from index_only import *
from target_audit import synthetic
from hand_sim import SIDES
Q=np.array([[0.,1,0],[-1.,0,0],[0.,0,1.]])
for s in SIDES:
    m=IndexHand(s);f=Filter(s);ar=[]
    for idx,a in enumerate([0,20,40,65,95,100]):
        r=synthetic(s,a)
        p=r['mp_world_xyz_m']
        assert np.allclose(index_curl(p),index_curl(p@Q+np.array([.3,-.4,.1])),atol=1e-6)
        for j in range(65):
            g,st=f.feed([r],(idx*65+j)/30)
            if g is None:continue
            x=m.step(g,1/30,p)
            assert x=='OK',x
        d=m.tips().copy()*1000
        assert closure(m)<.2
        ar.append((m.fraction,d))
    assert ar[0][0]<.01 and ar[-1][0]>.98
    assert abs(ar[-1][1][0,2]-ar[0][1][0,2])>80
    assert np.ptp(np.array([v[1][0,1] for v in ar]))<1.0
    old=m.d.qpos.copy()
    assert m.step(None,.033)=='HOLD' and np.array_equal(old,m.d.qpos)
    print(s,[(round(t,2),z[0].round(1).tolist()) for t,z in ar],'closure',closure(m),flush=True)
