from hand_sim import SIDES
from target_audit import synthetic
from flex4 import *
def hand(s,which,deg):
    p=synthetic(s,0)['mp_world_xyz_m'].copy()
    p[1:5]=p[1]+np.arange(4)[:,None]*np.array([.008,.008 if s=='Right' else -.008,.027])
    if which<3:
        t=synthetic(s,deg)['mp_world_xyz_m'];k=[5,9,13][which]
        p[k:k+4]=t[k:k+4]
    else:
        sign=1 if s=='Right' else -1
        u=p[1].copy()
        for j in range(3):
            a=np.deg2rad(deg*[0.,.5,1.3][j]);v=np.array([np.sin(a),sign*.30,np.cos(a)])
            u=u+.031*v/np.linalg.norm(v)
            p[j+2]=u
    return p
for s in SIDES:
 h=FlexFour(s)
 for f in range(4):
  h.reset()
  start=hand(s,f,0)
  for _ in range(25):
   out=h.step(True,1/30,start)
   assert out=='OK',out
  before=h.tips().copy()
  old=h.joints().copy()
  for a in range(0,104,2):
   p=hand(s,f,a)
   Q=np.array([[0.,1,0],[-1.,0,0],[0.,0,1.]])
   assert np.allclose(measure(p)[0],measure(p@Q+[1.,2,3])[0],atol=1e-6)
   for _ in range(3):
    result=h.step(True,1/30,p)
    assert result=='OK',(s,f,a,result)
  movement=np.linalg.norm(h.tips()-before,axis=1)*1000
  assert movement[f]>26 and np.max(np.delete(movement,f))<.003
  assert h.fractions[f]>.98 and np.max(np.delete(h.fractions,f))<1e-6,(s,f,h.fractions)
  q=h.cfg.q.copy()
  assert h.step(None,.03)=='HOLD'
  assert np.array_equal(h.cfg.q,q)
  assert closure(h)<.10
  print(s,'digit',f+1,'movement_mm',movement.round(2).tolist(),'fractions',h.fractions.round(2).tolist(),'closed',closure(h),flush=True)
