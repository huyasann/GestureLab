from flexthumb import *
from target_audit import synthetic
def sample(s,lift,inward):
    # Virtual hand: independent thumb base elevation in palm +Z; independent
    # thumb base axial azimuth toward the desired palm face. Straight thumb.
    p=synthetic(s,0)['mp_world_xyz_m'].copy()
    map=ThumbObserver();map.side_sign=1 if s=='Right' else -1
    _,z,y,x,_=map.axes(p)
    # Open meridian: thumbward y. Inward meridian: -normal x and less y.
    az=np.deg2rad(inward);el=np.deg2rad(lift)
    u=np.sin(el)*z+np.cos(el)*(np.cos(az)*y-np.sin(az)*x)
    for j in range(2,5):p[j]=p[1]+u*((j-1)*.028)
    return p
if __name__=='__main__':
 for s in ['Right','Left']:
    h=FlexThumb(s);h.kind='lift'
    h.thumb.calibrate(sample(s,15,0))
    variants={}
    for label,lv,iv in [('base',15,0),('up',55,0),('in',15,65),('both',55,65)]:
        h.reset()
        p=sample(s,lv,iv)
        v,raw=h.thumb.read(p,'lift')
        for _ in range(80):
            ret=h.step(True,.033,p)
            assert ret=='OK',(s,label,ret)
        assert clearance(h,h.pairs)>=1.
        V=h.tips()[3]*1000
        variants[label]=(v,raw,V,np.array(palm_size(h)))
        print(s,label,'cmd',v.round(3).tolist(),'lift/in_value',raw.round(3).tolist(),'worldPalmXZ',h.thumb.forensic(p).round(1).tolist(),'robot XYZ',V.round(1).tolist(),flush=True)
    base,up,inw=(variants[k] for k in ['base','up','in'])
    assert up[0][0]>base[0][0]+.60 and abs(up[0][1]-base[0][1])<.25
    assert abs(inw[0][0]-base[0][0])<1e-5 and inw[0][1]>base[0][1]+.50
    assert up[2][2]>base[2][2]+12.
    assert abs(inw[2][1])<abs(base[2][1])-8.
