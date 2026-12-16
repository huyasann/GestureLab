"""Read-only of the V1 solver; no camera or hardware."""
from hand_sim import BASE, Hand, Filter, project, targets, SIDES
from reach_v2 import map_target,features
import engine as gl, numpy as np,json
def probe(f, row, now, sent, sim):
    """Only trusted frames including name/handedness. Values remain in RAM."""
    if len(row)!=1 or f.last!=now or not np.isfinite(now):
        return None
    local=project(row[0]['mp_world_xyz_m'],f.side)
    adjusted=local.copy()
    adjusted[:3,0]-=f.bias
    adjusted[:3,0]-=.010
    adjusted[:3,1]+=np.array([.010,-.005,-.020])*(1 if f.side=='Right' else -1)
    clamped=targets(local,f.side,f.bias)
    actual=sim.tips()
    q=sim.joints().reshape(4,2)
    within=np.abs(q[:,:,None]-sim.bounds.reshape(4,2,2)).min(axis=-1)
    return dict(local=local,adjusted=adjusted,clamped=clamped,sent=sent,actual=actual,
                delta=1000*(clamped-adjusted),margin_deg=np.degrees(within.min(axis=1)),
                error_mm=None if sent is None else 1000*np.linalg.norm(sent-actual,axis=1))
def synthetic(side,a,wiggle=0.):
    """Fixed wrist; synthetic 3-phalanx bend degrees, not ground truth anatomy."""
    p=np.zeros((21,3))
    hand=1 if side=='Right' else -1
    for k,y,z,links in [(5,.028,.078,[.035,.021,.016]),(9,0.,.085,[.040,.024,.018]),(13,-.024,.078,[.035,.022,.017]),(17,-.044,.068,[.028,.017,.013])]:
        p[k]=[0,y*hand,z]
        for j,length in enumerate(links,1):
            th=np.radians(a*np.array([.7,1.5,2.0])[j-1])
            p[k+j]=p[k+j-1]+length*np.array([np.sin(th),0.,np.cos(th)])
    p[1:5]=[[.005,.022*hand,.01],[.009,.033*hand,.028],[.016,.045*hand,.058],[.028,.062*hand,.085]]
    p[4]+=np.array([.024,-.012*hand,.012])*(a/85.)
    p[8]+=wiggle*np.array([0.,hand,0.])
    return dict(side_raw=side,side_score=1.,xyz_normalized=p,mp_world_xyz_m=p,gesture='Open_Palm' if a<1 else 'Closed_Fist')
def mm(a):return (a*1000).round(2).tolist()
def rpt(tag, rows, f, h, i, settle=56):
    for j in range(settle):
        t=(i+j)/30
        g,status=f.feed(rows,t)
        if g is not None:
            r=h.step(g,1/30)
            assert r=='OK',r
    assert g is not None
    s=probe(f,rows,t,g,h)
    feat=features(rows[0]['mp_world_xyz_m'],f.side)
    feat[:,0]=np.clip(feat[:,0],0.,1.)
    feat[:,1]=np.clip(feat[:,1],-1.,1.)
    v2=map_target(feat,f.side)
    return dict(sample=tag,side=f.side,local_mm=mm(s['local']),unclipped_mm=mm(s['adjusted']),clamped_mm=mm(s['clamped']),sent_mm=mm(g),actual_mm=mm(s['actual']),removed_x_mm=s['delta'][:,0].round(2).tolist(),ik_error_mm=s['error_mm'].round(2).tolist(),margin_deg=s['margin_deg'].round(2).tolist(),v2_goal_mm=mm(v2),all_motors_deg=np.degrees(h.joints()).round(2).tolist(),limits_deg=np.degrees(h.bounds).round(2).tolist())
def test_sweep():
    records=[]
    for side in SIDES:
        f=Filter(side);h=Hand(side)
        for i,a in enumerate([0,10,20,35,50,65,80]):
            records.append(rpt(f'bend-{a}',[synthetic(side,a)],f,h,i*56))
        h.close()
    public=[]
    for name in ['victory','pointing_up','thumbs_up','thumbs_down','side/right_hands','side/left_hands']:
        frame=gl.read_image(BASE/'assets'/(name+'.jpg'))
        for j,row in enumerate(gl.run(frame,'gesture')['targets']):
            if row['side_score']<.8:continue
            side=row['side_raw'];f=Filter(side);h=Hand(side)
            public.append(rpt(f'{name}/{j}',[row],f,h,0,120))
            h.close()
    p=BASE/'results/v1_target_audit.json'
    p.write_text(json.dumps(dict(synthetic=records,public=public),indent=2),encoding='utf-8')
    for d in records+public:
        print(d['side'],d['sample'],'rawX',[a[0] for a in d['local_mm']],'+clipX',d['removed_x_mm'],'sentX',[a[0] for a in d['sent_mm']],'tipX',[a[0] for a in d['actual_mm']],'err',d['ik_error_mm'],'min-margin-deg',d['margin_deg'])
if __name__=='__main__': test_sweep()
