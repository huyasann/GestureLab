"""Local regression tests. No camera or serial device is used."""
from hand_sim import *
import cv2,engine as gl
import json
def test():
    records=[]
    for side in SIDES:
        h=Hand(side)
        assert h.m.nu==8 and h.m.neq>0
        assert all(h.m.jnt_limited[h.jids])
        rng=np.random.default_rng(21)
        x=np.zeros((21,3))
        x[9]=[0,0,.08];x[5]=[0,.025 if side=='Right' else -.025,.075]
        x[[8,12,16,4]]=[[.01,.03,.17],[.012,0,.18],[.014,-.03,.164],[.06,.06,.08]]
        P=project(x,side)
        Q=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        assert np.allclose(project(x@Q+[.4,1,2],side),P)
        v=Filter(side);v.calibrate()
        row=dict(side_raw=side,side_score=.92,xyz_normalized=x,mp_world_xyz_m=x,gesture='Open_Palm')
        for i in range(15):goal,mode=v.feed([row],.03*i)
        assert v.calib is None and np.allclose(v.bias,P[:3,0]) and mode=='TRACKING'
        assert v.feed([], .45)[1]=='HOLD'
        assert v.feed([], .90)[0] is None and v.last is None
        assert v.feed([row,row],.93)[0] is None
        for i in range(2):assert v.feed([row],1+i*.03)[0] is None
        assert v.feed([row],1.06)[0] is not None
        assert v.feed([{**row,'side_score':.4}],1.1)[0] is None
        assert v.feed([{**row,'mp_world_xyz_m':x*np.nan}],1.2)[0] is None
        assert v.feed([{**row,'mp_world_xyz_m':np.zeros_like(x)}],1.3)[0] is None
        for finger in range(4):
            h.reset()
            goal=h.zero.copy()
            goal[finger]+=[.035,0,-.045] if finger<3 else [-.025,(-1 if side=='Right' else 1)*.035,.03]
            for i in range(24):
                q=h.joints()
                assert h.step(goal,.03)=='OK'
                assert max(abs(h.joints()-q))<.106
                assert np.all(h.joints()>=h.bounds[:,0]-1e-6) and np.all(h.joints()<=h.bounds[:,1]+1e-6)
            movement=np.linalg.norm(h.tips()[finger]-h.zero[finger])*1000
            assert movement>5
            old=h.joints()
            assert h.step(None,.03)=='HOLD' and np.allclose(h.joints(),old)
            assert h.step(goal*np.nan,.03)=='BAD GOAL' and np.allclose(h.joints(),old)
            records.append(dict(side=side,finger=finger+1,movement_mm=round(movement,2),error_mm=round(np.linalg.norm(goal[finger]-h.tips()[finger])*1000,2)))
    results=[]
    for name in list(gl.SAMPLES)[:4]:
        frame=gl.read_image(BASE/'assets'/(name+'.jpg'))
        row=gl.run(frame,'gesture')['targets'][0]
        side=row['side_raw']
        f=Filter(side)
        h=Hand(side)
        for i in range(32):
            goal,mode=f.feed([row],i*.03)
            if goal is not None:assert h.step(goal,.03)=='OK'
        if goal is not None:
            h.renderer()
            cv2.imwrite(str(BASE/'results'/('sim_'+name+'.png')),h.view()[:,:,::-1])
            h.close()
        results.append(dict(sample=name,mode=mode,hand=side,side_score=row['side_score'],model_deg=np.degrees(h.joints()).round(2).tolist(),errors_mm=(np.linalg.norm(h.tips()-goal,axis=1)*1000).round(2).tolist() if goal is not None else None))
    (BASE/'results/simulation_tests.json').write_text(json.dumps(dict(simulated=records,public_samples=results),indent=2))
    print('PASS',records,results)
if __name__=='__main__':test()
