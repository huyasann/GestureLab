"""Two distal human links control one lateral robot-thumb axis (simulation only)."""
import numpy as np
from functools import lru_cache
from scipy.interpolate import LinearNDInterpolator
from scipy.optimize import least_squares
from flexthumb import FlexThumb,ThumbObserver,table,clearance,shell_groups
from flex4 import track
from hand_sim import BASE,mj,unit,SIDES
from pair_hand import PairHand,angle,closure
DB=BASE/'models/flexthumb_distal_lateral.npz'
NEUTRAL=1./3.
YOUT=63.;YIN=39.
def build():
    result={}
    for side in SIDES:
        sg=1 if side=='Right' else -1
        h=PairHand(side);slices,tab=track(side);part=slices[3]
        native=table(side)
        data=np.load(BASE/'models/flexthumb_grid.npz',allow_pickle=False)
        va=data[side+'_samples']
        est=LinearNDInterpolator(va[:,:2],va[:,2:])
        qlist=[]
        for y in np.linspace(YOUT,YIN,13):
            if y==55.:
                qlist.append(native[0,0].copy())
                continue
            want=np.array([26.,y])
            guess=np.asarray(est(want)).ravel()
            assert np.isfinite(guess).all(),(side,y)
            def apply(q):
                a=np.degrees(h.joints());a[6:]=q
                for i in range(18):
                    rs=h.drive(a,1/30)
                    if rs!='OK':raise RuntimeError(rs)
                return np.array([angle(h),h.tips()[3,1]*1000*sg])
            def residual(q):return apply(q)-want
            def jac(q):
                return np.column_stack([(apply(q+np.eye(2)[i]*.12)-apply(q-np.eye(2)[i]*.12))/.24 for i in range(2)])
            opt=least_squares(residual,guess,jac=jac,max_nfev=7,bounds=([-77,-77],[77,77]))
            actual=apply(opt.x)
            assert np.max(abs(actual-want))<.20 and closure(h)<.045
            qlist.append(h.cfg.q[part].copy())
        for state in range(0,49,4):
            for part_q in qlist:
                q=tab[state].copy();q[part]=part_q;h.cfg.update(q)
                assert clearance(h)>1.,(side,state,clearance(h))
        assert np.array_equal(qlist[4],native[0,0])
        result[side]=np.array(qlist)
        print(side,'13 fixed-bend lateral nodes checked both open and closed',flush=True)
    np.savez(DB,**result)
@lru_cache(maxsize=2)
def saved(s):
    with np.load(DB,allow_pickle=False) as f:return f[s].copy()

class DistalObserver(ThumbObserver):
    def __init__(self,side):
        super().__init__();self.side_sign=1 if side=='Right' else -1
        self.sign=1.;self.zero=None
    def two(self,p):
        p=np.asarray(p,dtype=float)
        if p.shape!=(21,3) or not np.isfinite(p).all():raise ValueError('landmarks')
        # MediaPipe thumb 2=MCP, 3=IP, 4=tip. No use of wrist->thumb root
        # or CMC->MCP in the control signal; fixed anatomical palm +Z.
        z=unit(p[9]-p[0])
        dirs=np.vstack([unit(p[3]-p[2]),unit(p[4]-p[3])])
        return np.degrees(np.arcsin(np.clip(dirs@z,-1.,1.)))
    def value(self,p):
        a,b=self.two(p)
        return float(.56*a+.44*b)
    def calibrate(self,p):
        self.zero=self.value(p)
    def read(self,p,kind='distal'):
        k=self.value(p)
        if self.zero is None:self.zero=k
        d=self.sign*(k-self.zero)
        # Signed, continuous; ±26 deg input covers each side. Keep neutral
        # physical pose exactly where the old "all-zero" thumb was.
        u=float(np.clip(d/26.,-1.,1.))
        y=NEUTRAL+u*((1-NEUTRAL) if u>=0 else NEUTRAL)
        return np.array([0.,y]),np.array([k,d])

class FlexDistal(FlexThumb):
    def __init__(self,s):
        super().__init__(s)
        self.arc=saved(s)
        self.thumb=DistalObserver(s)
        self.kind='distal'
        self.thumb_mix=np.array([0.,NEUTRAL])
    def reset(self):
        super().reset()
        self.thumb_mix=np.array([0.,NEUTRAL])
    def _thumb_pose(self,current,s):
        i=float(np.clip(s[1],0.,1.))*12
        k=min(11,int(i))
        a=current.copy();b=current.copy()
        sl=self.slices[3]
        a[sl]=self.arc[k];b[sl]=self.arc[k+1]
        return self._joint_mix(a,b,i-k)
    def level(self):
        y=self.thumb_mix[1]
        return (y-NEUTRAL)/((1-NEUTRAL) if y>=NEUTRAL else NEUTRAL)
if __name__=='__main__':build()
