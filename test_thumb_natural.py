import numpy as np
from flex_thumb_natural import NaturalThumb, FlexThumbNatural
from flex_thumb_cal import FlexThumbCal
from flexthumb import clearance,palm_size
from pair_hand import closure
from hand_sim import SIDES
from test_grip_sway import sample
def pose(s,m,sw=0.,longs=0.):
    o=NaturalThumb(s);p=sample(s,0,sw,longs)
    _,z,y,x,u=o.axes(p)
    if m=='near-root':
        p[1:5]+=-.037*y
    elif m=='away-root':
        p[1:5]+=.037*y
    elif m=='hinge-root':
        # More proximal shaft elevation closes inward while distal shape is fixed.
        q=p.copy()
        for k in [2,3,4]:
            v=p[k]-p[1]
            yy=v@y;zz=v@z
            a=np.pi/3
            q[k]=p[1]+(v@x)*x+(yy*np.cos(a)-zz*np.sin(a))*y+(zz*np.cos(a)+yy*np.sin(a))*z
        p=q
    elif m=='distal':
        p=sample(s,48,sw,longs)
    return p
def run():
 for s in SIDES:
    h=FlexThumbNatural(s);ref=FlexThumbCal(s)
    cases=['none','near-root','away-root','hinge-root','distal','none']
    q0=pose(s,'none')
    for x in (h,ref):
        x.thumb.calibrate(q0)
        x.thumb.record_end(pose(s,'none',-10),False)
        x.thumb.record_end(pose(s,'none',12),True)
    for m in cases:
      for l in (0,85):
       p=pose(s,m,0,l)
       inp,raw=h.thumb.read(p)
       r0=ref.thumb.read(p)[0]
       Q=np.array([[0,1.,0],[-1.,0,0],[0,0,1]])
       px=p@Q*.88+np.array([.24,.3,-.19])
       assert np.allclose(inp,h.thumb.read(px)[0],atol=1e-6)
       for _ in range(54):
        k=ref.step(True,.033,p);z=h.step(True,.033,p)
        assert k=='OK' and z=='OK',(s,m,k,z)
        assert np.array_equal(h.joints()[:6],ref.joints()[:6])
       assert closure(h)<.15 and clearance(h,h.pairs)>=1.
       print(s,m,'3 fingers flex:',l,'baseline %.2f new %.2f'%(r0[0],h.thumb_mix[0]),
        'base drive %.2f'%h.thumb.reach_drive,'tip toward palm %.2f'%h.thumb.reach_input,'palm mm %.1f'%palm_size(h)[0],flush=True)
       if m in ['near-root','distal']:assert h.thumb_mix[0]>.70,(s,m,h.thumb_mix)
       if m in ['none','away-root']:assert h.thumb_mix[0]<.01,(s,m,h.thumb_mix)
    for y in [-12,12]:
       for g in ['none','near-root','distal']:
        p=pose(s,g,y,80)
        for _ in range(52):
            k=ref.step(True,.033,p);z=h.step(True,.033,p)
            assert k=='OK' and z=='OK',(s,g,k,z)
        assert abs(h.sway()-ref.sway())<1e-8
        if g=='none':assert h.thumb_mix[0]<.02
        if g=='near-root':assert h.thumb_mix[0]>.60
    q=h.cfg.q.copy()
    assert h.step(None,.033)=='HOLD' and np.array_equal(q,h.cfg.q)
    h.close();ref.close()
if __name__=='__main__':run()
