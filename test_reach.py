"""Enhanced V2 acceptance tests: raw vs reachable markers, actual achieved tips."""
from hand_sim import *
from reach import *
import cv2,json,engine as gl
def check():
    out=[]
    for side in SIDES:
        sign=1. if side=='Right' else -1.
        p=np.zeros((21,3));p[9]=[0.,0.,.085]
        for k,y in [(5,.020),(9,0.),(13,-.020)]:
            p[k:k+4,1]=y*sign;p[k:k+4,2]=[.085,.115,.14,.16]
        p[4]=[-.024,sign*.073,.09]
        f=features(p,side)
        Q=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        assert np.allclose(f,features((p@Q+.5)*1.08,side))
        v=ReachFilter(side);v.calibrate()
        row=dict(side_raw=side,side_score=.91,xyz_normalized=p,mp_world_xyz_m=p,gesture='Open_Palm')
        for i in range(15):goal,mode=v.feed([row],i*.03)
        assert v.calib is None and mode=='TRACKING' and np.max(v.current[:3,0])<.01
        assert v.feed([], .45)[1]=='HOLD'
        assert v.feed([], .75)[1]=='NO HAND / FROZEN'
        assert v.feed([row,row],.86)[0] is None
        assert v.feed([dict(row,mp_world_xyz_m=np.zeros_like(p))],.92)[0] is None
        assert v.feed([dict(row,mp_world_xyz_m=p*np.nan)],.93)[0] is None
        h=Hand(side)
        for fidx in range(4):
            h.reset()
            for stage in [0,1]:
                f=np.zeros((4,2));f[fidx,0]=stage
                goal=map_target(f,side)
                for j in range(36):
                    prev=h.joints()
                    assert h.step(goal,.03)=='OK'
                    assert max(abs(h.joints()-prev))<.106
                if stage==0:before=h.tips()
            displacement=1000*np.linalg.norm(h.tips()-before,axis=1)
            assert displacement[fidx]>40 and max(np.delete(displacement,fidx))<3
            out.append(dict(side=side,finger=fidx+1,displacement_mm=displacement.round(3).tolist()))
    public=[]
    for name in list(gl.SAMPLES)[:4]:
        frame=gl.read_image(BASE/'assets'/(name+'.jpg'))
        row=gl.run(frame,'gesture')['targets'][0]
        side=row['side_raw'];h=Hand(side);f=ReachFilter(side)
        direct=targets(project(row['mp_world_xyz_m'],side),side,np.zeros(3))
        for i in range(32):
            goal,mode=f.feed([row],i*.03)
            if goal is not None:assert h.step(goal,.03)=='OK'
        assert goal is not None
        h.renderer()
        h.cfg.update(h.cfg.q.copy())
        pic=h.view()[:,:,::-1]
        cv2.imwrite(str(BASE/'results'/('trial_'+name+'.png')),pic)
        h.close()
        err=np.linalg.norm(goal-h.tips(),axis=1)*1000
        rec=dict(sample=name,side=side,curl=f.current[:,0].round(2).tolist(),goal_mm=(goal*1000).round(2).tolist(),achieved_mm=(h.tips()*1000).round(2).tolist(),retargeting_mm=(np.linalg.norm(goal-direct,axis=1)*1000).round(2).tolist(),ik_error_mm=err.round(2).tolist(),model_deg=np.degrees(h.joints()).round(1).tolist())
        public.append(rec)
        print(name,rec['curl'],rec['ik_error_mm'],rec['retargeting_mm'],flush=True)
    (BASE/'results/trial_reach_tests.json').write_text(json.dumps(dict(test_displacements=out,public_samples=public),indent=2))
    print('PASS independent movements, limits, coordinate transforms, tracking loss and four public images')
if __name__=='__main__':check()
