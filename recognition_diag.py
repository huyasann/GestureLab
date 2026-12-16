"""2D vs model-estimated depth bending breakdown. No hardware."""
import numpy as np
D=[(5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20),(1,2,3,4)]
LABELS=['INDEX','MIDDLE','RING','PINKY','THUMB']
def bend3(a,b,c):
    v=b-a;w=c-b
    den=np.linalg.norm(v)*np.linalg.norm(w)
    return np.degrees(np.arccos(np.clip(v@w/den,-1.,1.))) if den>1e-10 else np.nan
def metrics(xy,world,image_w):
    xy=np.asarray(xy,dtype=float);p=np.asarray(world,dtype=float)
    if xy.shape!=(21,2) or p.shape!=(21,3) or not np.isfinite(xy).all() or not np.isfinite(p).all():raise ValueError('bad landmarks')
    out=[]
    for a,b,c,d in D:
        k=np.array([[bend3(t[a],t[b],t[c]),bend3(t[b],t[c],t[d])] for t in [xy,p,p[:,:2]]])
        z=(p[[b,c,d],2]-p[a,2])*1000
        segments=np.linalg.norm(np.diff(xy[[a,b,c,d]],axis=0),axis=1)
        out.append(dict(b2=k[0],b3=k[1],model_xy=k[2],depth=z,pixels=segments.min(),weak=bool(segments.min()<max(5.,image_w*.009))))
    return out
if __name__=='__main__':
    from hand_sim import BASE
    from target_audit import synthetic
    import engine as gl, cv2, json
    report={}
    for a in [0,25,42]:
        # Cam looks straight along the depth-bending plane: true point model can
        # move in Z-camera with no sideways 2-D index line.
        p=synthetic('Right',a)['mp_world_xyz_m'][:,[1,2,0]]
        xy=p[:,:2]*1500+np.array([200.,30.])
        m=metrics(xy,p,480)[0]
        assert np.max(abs(m['b2']))<1e-5
        if a:assert m['b3'][0]>15 and np.ptp(m['depth'])>1.
        if a==0:assert np.max(abs(m['b3']))<1e-5
        report[f'synthetic-{a}']=m
    for name in ['victory','pointing_up','thumbs_up','thumbs_down','side/right_hands','side/right_hands_rotated','side/left_hands','side/left_hands_rotated']:
        img=gl.read_image(BASE/'assets'/f'{name}.jpg')
        for label,im in [('native',img),('mirror',cv2.flip(img,1)),('rotate90',cv2.rotate(img,cv2.ROTATE_90_CLOCKWISE))]:
            for i,row in enumerate(gl.run(im,'gesture')['targets']):
                if not row.get('side_score',0)>.8:continue
                vals=metrics(row['xy_px'],row['mp_world_xyz_m'],im.shape[1])
                report[f'{name}/{label}/{i}/{row["side_raw"]}']=vals
    def serial(a):
        if isinstance(a,np.ndarray):return a.round(2).tolist()
        if isinstance(a,np.generic):return a.item()
        raise TypeError(type(a))
    (BASE/'results'/'recognition_angle_audit.json').write_text(json.dumps(report,default=serial,indent=2),encoding='utf-8')
    public=[(k,v) for k,v in report.items() if not k.startswith('synthetic')]
    print('3 analytic checks +',len(public),'public detections incl rotated/mirrored; no annotated 3D ground truth')
    for k,v in public:
        if k.startswith('side/') and '/native/' in k: print(k,[(x['b2'].round(1).tolist(),x['b3'].round(1).tolist(),x['weak']) for x in v])
