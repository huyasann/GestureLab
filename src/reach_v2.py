"""Reachable target model. Use normalized hand geometry, not gesture labels."""
import numpy as np
from hand_ik_v2 import BASE, Hand, SIDES, Filter, project, unit
from functools import lru_cache
CACHE=BASE/'models'/'enhanced_workspace.npz'
def workspace(side):
    from hand_sim import Hand as GridHand
    h=GridHand(side)
    sign=1 if side=='Right' else -1
    table=np.zeros((9,7,4,3))
    for i,c in enumerate(np.linspace(0,1,9)):
        for j,s in enumerate(np.linspace(-1,1,7)):
            h.reset()
            goal=h.zero.copy()
            goal[:3,0]=.005+.060*np.sin(2.35*c)
            goal[:3,1]+=sign*.022*s*(1-.65*c)
            goal[:3,2]=[.186,.181,.170]-.110*c
            goal[3]=[.070+.026*s, sign*(.082-.080*c),.091+.01*c-.012*s]
            for _ in range(28):
                if h.step(goal,.036)!='OK':raise RuntimeError('invalid workspace')
            table[i,j]=h.tips()
    return table
@lru_cache(maxsize=2)
def lut(side):
    with np.load(CACHE,allow_pickle=False) as z:
        return z[side].copy()
def map_target(features,side):
    grids=lut(side)
    x,y=features[:,0]*8,3+features[:,1]*3
    i=np.minimum(x.astype(int),7);j=np.minimum(y.astype(int),5)
    a=(x-i)[:,None];b=(y-j)[:,None];k=np.arange(4)
    return (1-a)*((1-b)*grids[i,j,k]+b*grids[i,j+1,k])+a*((1-b)*grids[i+1,j,k]+b*grids[i+1,j+1,k])
def features(xyz,side):
    p=np.asarray(xyz,dtype=float)
    tips=project(p,side)
    z=unit(p[9]-p[0])
    sign=1 if side=='Right' else -1
    x=unit(np.cross(sign*(p[0]-p[5]),z))
    y=-np.cross(z,x)
    raw=np.zeros((4,2))
    for i,k in enumerate([5,9,13]):
        vec=p[k+3]-p[k]
        length=np.linalg.norm(np.diff(p[k:k+4],axis=0),axis=1).sum()
        if not .02<length<.16:raise ValueError('finger length')
        raw[i,0]=(.94-vec@z/length)/1.07
        raw[i,1]=sign*(vec@y)/(length*.40)
    size=np.linalg.norm(p[9]-p[0])
    if not .026<size<.18:raise ValueError('palm length')
    raw[3,0]=(.87-sign*tips[3,1]/size)/.80
    raw[3,1]=(-tips[3,0]/size-.38)/.55
    return raw
class ReachFilter(Filter):
    def __init__(self,side):
        super().__init__(side)
        self.offset=np.zeros((4,2))
        self.current=None
    def feed(self,rows,now):
        items=[a for a in rows if a['side_raw']==self.side and a['side_score']>=.8]
        if len(items)!=1:return self.missing(now)
        row=items[0]
        try:f=features(row['mp_world_xyz_m'],self.side)
        except ValueError:return self.missing(now)
        wrist=np.asarray(row['xyz_normalized'][0][:2])
        if self.last is not None and (now-self.last>.25 or np.linalg.norm(wrist-self.anchor)>.28):
            self.reset()
            if self.calib is not None:self.calib=[]
        if self.calib is not None:
            if row.get('gesture')=='Open_Palm' and np.max(f[:3,0])<.35:
                self.calib.append(f.copy())
                if len(self.calib)>=15:
                    bias=np.median(self.calib,axis=0)
                    self.offset[:,0]=np.clip(bias[:,0],-.10,.25)
                    self.offset[:3,1]=np.clip(bias[:3,1],-.55,.55)
                    self.calib=None
            else:self.calib=[]
        f-=self.offset
        f[:,0]=np.clip(f[:,0],0,1)
        f[:,1]=np.clip(f[:,1],-1,1)
        dt=1/30 if self.last is None else max(1e-4,min(.10,now-self.last))
        self.last=now;self.anchor=wrist.copy();self.count+=1
        if self.prev is None:self.prev=f
        else:
            delta=f-self.prev
            alpha=1-np.exp(-dt*(12+np.minimum(20,abs(delta)*60)))
            self.prev+=np.clip(delta*alpha,-5*dt,5*dt)
        if self.calib is not None:return None,f'OPEN PALM  {len(self.calib)}/15'
        if self.count<3:return None,'ACQUIRING'
        self.current=self.prev.copy()
        return map_target(self.prev,self.side),'TRACKING'
if __name__=='__main__':
    np.savez(CACHE,**{side:workspace(side) for side in SIDES})
    print('Validated reachable grids:',CACHE)
