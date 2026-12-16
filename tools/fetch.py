"""Local hand lab. Public, documented weights only. No camera, no upload."""
from pathlib import Path
import concurrent.futures as cf, hashlib,json,urllib.request,zipfile,shutil
from urllib.parse import urlparse
from project_paths import BASE as base
u="https://download.openmmlab.com/mmpose/v1/projects/"
urls={'models/gesture_recognizer.task':'https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task','models/hand_landmarker.task':'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'}
urls.update({'assets/'+x+'.jpg':'https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/'+x+'.jpg' for x in ['thumbs_up','pointing_up','victory','thumbs_down']})
urls.update({'models/'+k+'.onnx':u+v+'.zip' for k,v in {
'hand_det':'rtmposev1/onnx_sdk/rtmdet_nano_8xb32-300e_hand-267f9c8f',
'hand_pose':'rtmposev1/onnx_sdk/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320',
'person_det':'rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9',
'rtmw':'rtmw/onnx_sdk/rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122'}.items()})
def grab(item):
    name,url=item
    dst=base/name
    dst.parent.mkdir(exist_ok=True)
    tmp=dst.with_suffix('.download')
    try:
        if not dst.is_file():
            with urllib.request.urlopen(url,timeout=90) as src,tmp.open('wb') as out:
                if urlparse(src.geturl()).scheme!='https':raise ValueError('insecure redirect')
                shutil.copyfileobj(src,out)
            if url.endswith('.zip'):
                with zipfile.ZipFile(tmp) as z:
                    targets=[x for x in z.infolist() if x.filename.endswith('.onnx') and x.file_size<700*1024**2]
                    if len(targets)!=1: raise ValueError([x.filename for x in targets])
                    with z.open(targets[0]) as src,dst.with_suffix('.part').open('wb') as out:shutil.copyfileobj(src,out)
                dst.with_suffix('.part').replace(dst)
            else:tmp.replace(dst)
        with dst.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
        print(name,dst.stat().st_size,sha,flush=True)
        return dict(file=name,url=url,bytes=dst.stat().st_size,sha256=sha)
    except Exception as e:print(name,repr(e),flush=True);return dict(file=name,url=url,error=repr(e))
if __name__=='__main__':
    with cf.ThreadPoolExecutor(4) as pool: rows=list(pool.map(grab,urls.items()))
    (base/'assets.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    if any('error' in v for v in rows):raise SystemExit(1)
