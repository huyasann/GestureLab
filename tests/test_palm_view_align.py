from grip_sway_aligned import *
from palm_view_align import REFLECT
from target_audit import synthetic
import numpy as np
def test():
 for s in SIDES:
    h=FlexGripSway(s)
    h.renderer()
    same=h.cfg.q.copy()
    camera=PalmView()
    p=palm_pts(synthetic(s,70)['mp_world_xyz_m'],s)
    assert p[:,:][8,0]<-.03
    robot=h.tips()*1000
    assert (robot[:3,0]>5.).all()
    for a,e in [(0.,0.),(27.,16.),(94.,-26.),(180.,0.),(-31.,42.)]:
      for mir in (False,True):
        camera.az=a;camera.el=e;camera.mirror=mir
        camera.robot_camera(h.cam)
        h.render.update_scene(h.d,camera=h.cam,scene_option=h.option)
        cc=h.render.scene.camera[0]
        r,u,n=camera.basis()
        actual_forward=cc.forward
        kr=np.cross(actual_forward,cc.up)
        assert np.allclose(actual_forward*REFLECT,-n,atol=1e-6)
        assert np.allclose(kr*REFLECT*(-1 if mir else 1),r,atol=1e-6)
        assert np.allclose(cc.up*REFLECT,u,atol=1e-6)
        assert np.array_equal(same,h.cfg.q)
        b=np.full((362,448,3),0,np.uint8)
        projector=axes(b,camera,np.array([0.,0.,65.]))
        if a==0.:
          px=projector(p[[4,12]]*1000)
          rx=(robot[3]-robot[1])@kr*(-1 if mir else 1)
          assert np.sign(px[0,0]-px[1,0])==np.sign(rx)
    h.close()
    print(s,'palm/back/+three oblique views, mirrored and unmirrored: 10 same projections; full poses unchanged')
if __name__=='__main__':test()
