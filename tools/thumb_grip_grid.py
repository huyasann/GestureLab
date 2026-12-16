"""Build a signed, closed-chain thumb workspace. Simulation only."""
import numpy as np
from pathlib import Path
from scipy.interpolate import LinearNDInterpolator
from scipy.optimize import least_squares
from pair_hand import PairHand,angle,closure
from flex4 import track
from hand_sim import SIDES,BASE
SAVE=BASE/'models/thumb_grip_sway.npz'
def build():
    data={}
    for side in SIDES:
        h=PairHand(side); sl,tab=track(side); index=sl[3]; h.cfg.update(tab[0])
        sign=1 if side=='Right' else -1
        pose=[]
        for c0 in np.linspace(-40.,34.,11):
            for d in np.linspace(-22.,25.,12):
                c=c0*sign
                q=np.degrees(h.joints());q[6:]=[c+d,c-d]
                for _ in range(25):
                    sts=h.drive(q,1/30)
                    if sts!='OK':break
                if sts!='OK' or closure(h)>.045 or h.d.ncon:continue
                phi=angle(h);y=1000*sign*h.tips()[3,1]
                if np.linalg.norm(q[6:]-np.degrees(h.joints()[6:]))>.06:continue
                pose.append([phi,y,*q[6:]])
        pose=np.array(pose)
        interp=LinearNDInterpolator(pose[:,:2],pose[:,2:])
        boxA=[26.,45.]
        # Shared rectangle inside the sampled workspace. Avoid extrapolation.
        boxY=[62.,39.]
        co=[]
        for t in np.linspace(0,1,7):
            for o in np.linspace(0,1,7):
                want=np.array([boxA[0]+t*(boxA[1]-boxA[0]),boxY[0]+o*(boxY[1]-boxY[0])])
                q=np.asarray(interp(want)).ravel()
                if not np.isfinite(q).all():
                    print('outside',side,want,'range',pose[:,:2].min(axis=0),pose[:,:2].max(axis=0),flush=True)
                    raise ValueError('workspace rectangle outside convex hull')
                def apply(q):
                    v=np.degrees(h.joints());v[6:]=q
                    for _ in range(14):
                        stat=h.drive(v,1/30)
                        if stat!='OK':raise ValueError(stat)
                    return np.array([angle(h),1000*sign*h.tips()[3,1]])
                def residual(q):return (apply(q)-want)
                # Numeric rounding / last pose couple precision effects: central
                # difference is large enough to measure real geometric sensitivity.
                def jac(q):
                    return np.column_stack([(apply(q+np.eye(2)[i]*.13)-apply(q-np.eye(2)[i]*.13))/.26 for i in range(2)])
                fit=least_squares(residual,q,jac=jac,bounds=([-77,-77],[77,77]),max_nfev=8,ftol=.0001)
                actual=apply(fit.x)
                if np.max(abs(actual-want))>.25 or closure(h)>.045 or h.d.ncon:raise ValueError((side,want,actual,h.d.ncon))
                co.append(h.cfg.q[index].copy())
        data[side]=np.array(co).reshape(7,7,-1)
        data[side+'_samples']=pose
        print(side,len(pose),'valid model samples -> verified 7x7, bend 26 to 45 deg and sway across +23 mm',flush=True)
    np.savez(SAVE,**data)
if __name__=='__main__':build()
