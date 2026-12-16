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