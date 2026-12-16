"""Only view transforms: anatomical palm and official Enhanced display share a camera."""
import numpy as np
from target_orbit import View
REFLECT=np.array([-1.,1.,1.])

class PalmView(View):
    def reset(self):
        self.az=0.;self.el=0.;self.zoom=1.;self.mirror=False;self.face_flip=False
    def orientation(self):
        a,e=np.deg2rad([self.az,self.el])
        right=np.array([-np.sin(a),np.cos(a),0.])
        up=np.array([-np.cos(a)*np.sin(e),-np.sin(a)*np.sin(e),np.cos(e)])
        camera=np.array([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)])
        return right,up,camera
    def basis(self):
        right,up,camera=self.orientation()
        return right*REFLECT*(-1 if self.mirror else 1),up*REFLECT,camera*REFLECT
    def robot_camera(self,cam):
        cam.azimuth=180.+self.az+(180. if self.face_flip else 0.)
        cam.elevation=self.el if self.face_flip else -self.el
        cam.distance=.35/self.zoom
    def label(self):
        c=np.cos(np.deg2rad(self.az))*np.cos(np.deg2rad(self.el))
        return ('PALM FRONT' if c>.23 else 'BACK' if c<-.23 else 'SIDE')+(' / MIRRORED VIEW' if self.mirror else '')
