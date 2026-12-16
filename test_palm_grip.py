from flex_palm_grip import *
from flex4 import FlexFour
from test_grip_sway import sample
from pair_hand import angle,closure
from hand_sim import SIDES,mj
from flexthumb import palm_size,clearance
def run():
 for side in SIDES:
    alt=FlexPalmGrip(side);old=FlexGripArc(side);ref=FlexFour(side)
    sg=1 if side=='Right' else -1
    Q=np.array([[0,1.,0],[-1.,0,0],[0,0,1.]])
    for h in (alt,old):h.thumb.calibrate(sample(side,0,0))
    results={};best=999.
    for a,b in [(0,0),(25,0),(50,0),(65,0),(0,-34),(0,34),(50,-34),(50,34),(10,0),(0,0)]:
        ok=0;gr=[-999,-999]
        for i in range(58):
            p=sample(side,a,b,min(90,1.9*a))
            q=ref.step(True,.033,p)
            ra=alt.step(True,.033,p)
            ro=old.step(True,.033,p)
            assert q=='OK' and ra=='OK' and ro=='OK',(side,a,b,q,ra,ro)
            assert np.array_equal(alt.joints()[:6],old.joints()[:6])
            assert np.array_equal(alt.joints()[:6],ref.joints()[:6])
            best=min(best,clearance(alt,alt.pairs))
            assert best>1.
            assert closure(alt)<.15
        d=np.array([palm_size(alt)[0],palm_size(old)[0],sg*alt.tips()[3,1]*1000,sg*old.tips()[3,1]*1000,angle(alt),angle(old)])
        print(side,(a,b),'distNew/old,Ynew/old,bendNew/old',d.round(2),'gap',round(clearance(alt,alt.pairs),2),'sway inputs',alt.sway(),old.sway(),flush=True)
        results[a,b]=d
    assert results[50,0][2]<results[0,0][2]-10
    assert results[50,0][0]<results[0,0][0]-15
    assert results[50,0][0]<results[50,0][1]-2
    for k in [(0,34),(0,-34)]:assert np.allclose(results[k][2],results[k][3],atol=.1)
    assert results[50,-34][2]>results[50,34][2]+3.
    print(side,'validated min distance',best,flush=True)
if __name__=='__main__':run()
