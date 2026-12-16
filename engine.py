"""GestureLab | offline inference. No network or camera calls."""
import os
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import json, argparse, time, statistics, contextlib
from functools import lru_cache
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageOps
import onnxruntime as ort
ort.set_default_logger_severity(3)
cv2.setNumThreads(2)
BASE=Path(__file__).resolve().parent
OUT=BASE/'results'
MODELS=BASE/'models'
NAMES={'gesture':'MediaPipe · Gesture','landmark':'MediaPipe · Hand','rtm':'RTMPose · Hand','whole':'RTMW · 2D','depth':'RTMW3D · X'}
NAMES['yolo']='YOLO11n · Hand'
NAMES['hagrid']='HaGRIDv2 · 34 类'
NAMES['sapiens']='Sapiens · 0.3B'
HAGRID='grabbing grip holy point call three3 timeout xsign hand_heart hand_heart2 little_finger middle_finger take_picture dislike fist four like mute ok one palm peace peace_inverted rock stop stop_inverted three three2 two_up two_up_inverted three_gun thumb_index thumb_index2 no_gesture'.split()
SAMPLES={'victory':'胜利','pointing_up':'上指','thumbs_up':'点赞','thumbs_down':'倒赞','pose':'全身'}
HAND=[(0,1,2,3,4),(0,5,6,7,8),(5,9,10,11,12),(9,13,14,15,16),(13,17,18,19,20),(0,17)]
BODY=[(15,13,11,5,7,9),(16,14,12,6,8,10),(5,6),(11,12),(3,1,0,2,4)]
COLORS=[(21,176,255),(55,231,218),(95,244,152),(245,195,80),(250,120,215),(220,215,215)]
def read_image(path):
    with Image.open(path) as f:
        if f.width*f.height>25_000_000:raise ValueError('图片过大，限 2500 万像素')
        return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(f).convert('RGB')),cv2.COLOR_RGB2BGR)
def modelpath(name):
    p = MODELS / name
    if not p.is_file():raise FileNotFoundError(str(p))
    return str(p)
@lru_cache(maxsize=8)
def model(key):
    if key in ('landmark','gesture'):
        import mediapipe as mp
        v=mp.tasks.vision
        a,b=('GestureRecognizer','gesture_recognizer') if key=='gesture' else ('HandLandmarker','hand_landmarker')
        opts=getattr(v,a+'Options')(base_options=mp.tasks.BaseOptions(model_asset_path=modelpath(b+'.task')),num_hands=4)
        return getattr(v,a).create_from_options(opts)
    if key=='sapiens':
        import sapiens_local,rtmlib
        return (rtmlib.YOLOX(modelpath('person_det.onnx'),model_input_size=(416,416),backend='onnxruntime',device='cpu'),sapiens_local.load(modelpath('sapiens.pth')))
    if key=='yolo':
        import yolo_local
        return yolo_local.net(modelpath('hand_yolo.pt'))
    if key=='hagrid':
        import torch, torchvision
        net=torchvision.models.mobilenet_v3_small(weights=None,num_classes=34)
        net.load_state_dict(torch.load(modelpath('MobileNetV3_small.pth'),map_location='cpu',weights_only=True)['MODEL_STATE'],strict=True)
        return net.eval()
    import rtmlib
    if key=='rtm':
        return rtmlib.Hand(det=modelpath('hand_det.onnx'),pose=modelpath('hand_pose.onnx'))
    if key in ('whole','depth'):
        cls=rtmlib.Wholebody3d if key=='depth' else rtmlib.Wholebody
        return cls(det=modelpath('person_det.onnx'),det_input_size=(416,416),
                   pose=modelpath('rtmw3d.onnx' if key=='depth' else 'rtmw.onnx'),
                   pose_input_size=(288,384) if key=='depth' else (192,256))
    raise ValueError(key)
def rounded(xs):return np.round(np.asarray(xs,dtype=float),6).tolist()
def run(frame,key):
    m=model(key)
    h,w=frame.shape[:2]
    t=time.perf_counter()
    rows=[]
    data=dict(engine=key,model=NAMES[key],image_px=[w,h],origin='top-left; +x right, +y down',device='cpu',targets=rows)
    if key in ('gesture','landmark'):
        import mediapipe as mp
        rgb=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        r=m.recognize(rgb) if key=='gesture' else m.detect(rgb)
        data['z_note']='mp_world_xyz_m is hand-centered (estimated), NOT camera range. normalized z is wrist-relative.'
        for i,points in enumerate(r.hand_landmarks):
            side=r.handedness[i][0]
            rec=dict(kind='hand',side_raw=side.category_name,side_score=side.score,
                     xy_px=rounded([[a.x*w,a.y*h] for a in points]),
                     xyz_normalized=rounded([[a.x,a.y,a.z] for a in points]),
                     mp_world_xyz_m=rounded([[a.x,a.y,a.z] for a in r.hand_world_landmarks[i]]))
            if key=='gesture' and r.gestures[i]:
                c=r.gestures[i][0]
                rec.update(gesture=c.category_name,gesture_score=c.score)
            rows.append(rec)
    elif key=='sapiens':
        import sapiens_local
        data['layout']='Goliath 308, right hand 21..41, left hand 42..62, wrist last'
        det,sd=m
        for box in det(frame):
            xy,scores=sapiens_local.infer(sd,frame,box)
            rows.append(dict(kind='person',box_xyxy_px=rounded(box),xy_px=rounded(xy),keypoint_scores=rounded(scores)))
    elif key=='yolo':
        import yolo_local
        rows.extend(yolo_local.forward(m,frame))
    elif key=='hagrid':
        import torch
        ratio=224/max(h,w)
        rw,rh=max(1,round(w*ratio)),max(1,round(h*ratio))
        rgb=cv2.cvtColor(cv2.resize(frame,(rw,rh)),cv2.COLOR_BGR2RGB)
        x,y=(224-rw)//2,(224-rh)//2
        canvas=np.full((224,224,3),144,dtype=np.float32)
        canvas[y:y+rh,x:x+rw]=rgb
        canvas=(canvas/255.-[.54,.499,.474])/[.234,.235,.231]
        img=torch.from_numpy(canvas.transpose(2,0,1).astype(np.float32)).unsqueeze(0)
        with torch.inference_mode():s=m(img).softmax(dim=1)[0].numpy()
        top=[dict(label=HAGRID[i],score=float(s[i])) for i in np.argsort(-s)[:3]]
        data['top3']=top
        data['classification_scope']='full-frame argmax, not a hand detector'
        rows.append(dict(kind='frame',gesture=top[0]['label'],gesture_score=top[0]['score'],xy_px=[]))
    elif key in ('whole','depth','rtm'):
        # rtmlib.pose_model defaults to the full image on an empty detector result.
        # Keep an empty result truly empty rather than hallucinating landmarks.
        boxes=m.det_model(frame)
        if len(boxes):
            data['raw_detections']=len(boxes)
            if key=='rtm':data['min_hand_mean_score']=.20
            preds=m.pose_model(frame,bboxes=boxes)
            coords,scores=preds[-1] if key=='depth' else preds[0],preds[1]
            for i,box in enumerate(boxes):
                if key=='rtm' and not float(scores[i].mean())>=.20:
                    data.setdefault('rejected_hands',[]).append(dict(mean_score=float(scores[i].mean()),box_xyxy_px=rounded(box)))
                    continue
                rec=dict(kind='hand' if key=='rtm' else 'person',box_xyxy_px=rounded(box),
                         xy_px=rounded(coords[i]),keypoint_scores=rounded(scores[i]))
                if key=='depth':rec.update(z_model=rounded(preds[0][i,:,2]),xyz_simcc=rounded(preds[2][i]))
                rows.append(rec)
        if key!='rtm':data['hand_indices_0based_inclusive']={'left':[91,111],'right':[112,132]}
        if key=='depth':data['z_note']='z_model: RTMPose3d decoded relative model coordinate, not calibrated camera distance. xyz_simcc: internal coordinates only.'
    data['elapsed_ms']=round(1000*(time.perf_counter()-t),2)
    return data
def annotate(frame,data,threshold=.30):
    out=frame.copy()
    size=max(1,round(min(out.shape[:2])/360))
    for row in data['targets']:
        xy=np.rint(row['xy_px']).astype(np.int32)
        valid=np.asarray(row.get('keypoint_scores',np.ones(len(xy))))>=threshold
        def draw(paths,offset=0,dim=False):
            for c,chain in enumerate(paths):
                color=(235,222,145) if dim else COLORS[c]
                for a,b in zip(chain[:-1],chain[1:]):
                    a+=offset;b+=offset
                    if valid[a] and valid[b]:
                        cv2.line(out,tuple(xy[a]),tuple(xy[b]),(35,31,17),size+2,cv2.LINE_AA)
                        cv2.line(out,tuple(xy[a]),tuple(xy[b]),color,size+1,cv2.LINE_AA)
            for i in set(sum((list(k) for k in paths),[])):
                j=i+offset
                if valid[j]:
                    cv2.circle(out,tuple(xy[j]),size+2,(25,24,14),-1,cv2.LINE_AA)
                    cv2.circle(out,tuple(xy[j]),size+1,(250,255,244),-1,cv2.LINE_AA)
        if len(xy)==0:
            text=f"{row['gesture']}   {row['gesture_score']:.1%}"
            cv2.rectangle(out,(0,0),(min(out.shape[1],350),42),(29,35,28),-1)
            cv2.putText(out,text,(10,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(190,248,171),2,cv2.LINE_AA)
        if len(xy)==21:draw(HAND)
        elif len(xy)==308:
            draw([(13,11,9,5,7,62),(14,12,10,6,8,41),(5,6),(9,10),(3,1,0,2,4)],dim=True)
            for s in (21,42):draw([(20,b+3,b+2,b+1,b) for b in range(0,20,4)],s)
            for i in range(63,308):
                if valid[i]:cv2.circle(out,tuple(xy[i]),size,(225,242,235),-1,cv2.LINE_AA)
        elif len(xy)==133:
            draw(BODY,dim=True)
            for s in (91,112):draw(HAND,s)
            for i in range(23,91):
                if valid[i]:cv2.circle(out,tuple(xy[i]),size,(225,242,235),-1,cv2.LINE_AA)
    return out
def save(path,frame,data):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    path.with_suffix('.json').write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
    ok,buf=cv2.imencode('.png',annotate(frame,data))
    if not ok:raise IOError('无法导出图片')
    path.with_suffix('.png').write_bytes(buf.tobytes())
def bench(selection):
    recs=[]
    for key in selection:
        if key=='sapiens':continue  # use --engine sapiens for this long single-frame job
        base=['pose'] if key in ('whole','depth') else list(SAMPLES)[:4]
        run(read_image(BASE/'assets'/(base[0]+'.jpg')),key)
        for name in base:
            frame=read_image(BASE/'assets'/(name+'.jpg'))
            runs=[run(frame,key) for _ in range(3)]
            data=runs[-1]
            data['timing_3_ms']=[r['elapsed_ms'] for r in runs]
            save(OUT/(name+'_'+key),frame,data)
            rec=dict(sample=name,engine=key,n=len(data['targets']),points=[len(x['xy_px']) for x in data['targets']],gesture=[x.get('gesture') for x in data['targets']],median_ms=statistics.median(data['timing_3_ms']))
            print(rec,flush=True)
            recs.append(rec)
        fake=run(np.zeros((480,640,3),np.uint8),key)
        print('black',key,len(fake['targets']),flush=True)
        if key in ('gesture','landmark','rtm','whole','depth'):assert not fake['targets']
    (OUT/'summary.json').write_text(json.dumps(recs,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=BASE/'assets/victory.jpg')
    p.add_argument('--engine',choices=NAMES,default='gesture')
    p.add_argument('--output',type=Path)
    p.add_argument('--bench',action='store_true')
    a=p.parse_args()
    if a.bench:bench(NAMES)
    else:
        frame=read_image(a.input);data=run(frame,a.engine)
        path=a.output or OUT/(a.input.stem+'_'+a.engine)
        save(path,frame,data);print(path.with_suffix('.json'))
