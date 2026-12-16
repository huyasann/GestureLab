from flex_thumb_cal import *
from flex_palm_grip import *
from test_grip_sway import sample
from flexthumb import clearance
from hand_sim import SIDES
from pair_hand import angle,closure
for side in SIDES:
 h=FlexThumbCal(side); p=sample(side,0,0)
 h.thumb.calibrate(p)
 assert h.thumb.record_end(sample(side,0,-10),False)
 assert h.thumb.record_end(sample(side,0,12),True)
 assert h.thumb.calibration=='two ends set'
 for g,y in [(0,0),(0,12),(0,-10),(0,.6),(50,12),(50,-10),(50,0),(0,0)]:
    q=sample(side,g,y,min(g*1.8,90))
    for _ in range(50):
        r=h.step(True,.033,q)
        assert r=='OK',r
    assert clearance(h,h.pairs)>1. and closure(h)<.15
    if y==12:assert h.sway()>.98
    if y==-10:assert h.sway()<-.98
    if abs(y)<1.:assert abs(h.sway())<.02
    if g==0:assert h.thumb_mix[0]<.01
    if g>0:assert h.thumb_mix[0]>.98
    print(side,g,y,'GRIP',round(h.thumb_mix[0],2),'SWAY',round(h.sway(),2),'shell',round(clearance(h,h.pairs),2),flush=True)
 q=h.cfg.q.copy(); assert h.step(None,.033)=='HOLD' and np.array_equal(q,h.cfg.q)
