"""Lock local public model bytes; no online lookup, no image access."""
from pathlib import Path
from hashlib import sha256,file_digest
import json
BASE=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()
def lock():
    docs=BASE/'docs';urls={x['file']:x['url'] for x in json.load(open(BASE/'assets.json'))}
    urls.update({
    'assets/pose.jpg':'https://storage.googleapis.com/mediapipe-assets/pose.jpg',
    'models/rtmw3d.onnx':'https://huggingface.co/Soykaf/RTMW3D-x/resolve/a4f0d54c52ee44ee4e1dda1936d714490c6234d2/onnx/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx',
    'models/hand_yolo.pt':'https://raw.githubusercontent.com/chrismuntean/YOLO11n-pose-hands/bda894403f378d2a298d2f88ae9d5ed6d4e9f8e3/runs/pose/train/weights/best.pt',
    'models/MobileNetV3_small.pth':'https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/models/MobileNetV3_small.pth',
    'models/sapiens.pth':'https://huggingface.co/facebook/sapiens-pose-0.3b/resolve/e087df1cc7edff8b0e07054246234f8c3a9f36ff/sapiens_0.3b_goliath_best_goliath_AP_573.pth',
    'models/enhanced_workspace.npz':'local:python reach_v2.py'})
    for entry in json.load(open(docs/'rtmpose3d/info.json'))[2:4]:
        urls['models/'+entry['path']]='https://huggingface.co/rbarac/rtmpose3d/resolve/1333f57d90dc9222a9989c93c5b8d924d813b347/'+entry['path']
    items=[dict(file=n,url=url,bytes=(BASE/n).stat().st_size,sha256=sha(BASE/n)) for n,url in urls.items()]
    repos=[json.load(open(p)) for p in sorted(docs.glob('*/source.json'))]
    repos.extend([{'repo':'pollen-robotics/AmazingHand','sha':'31bfc548270a306829c7a3acdad19f643f53f618','branch':'Amazing-Hand-Enhanced'}, {'repo':'pollen-robotics/AmazingHand','sha':'eb78a9dfa67b1cbba288a021eb21d2b939508b18','branch':'AH-Enhanced-Demo'}])
    (BASE/'sources.lock.json').write_text(json.dumps(dict(repos=repos,files=items),indent=2))
    print('locked',len(items),len(repos))
if __name__=='__main__':lock()
