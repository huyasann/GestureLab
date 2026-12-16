"""Restore pinned upstream resources without shipping weights, CAD, or media."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from hashlib import sha256,sha1
from urllib.request import Request,urlopen
from urllib.parse import urlparse
import argparse, json, ssl, zipfile, tempfile, sys, subprocess, time
from project_paths import BASE as ROOT
COMMIT='eb78a9dfa67b1cbba288a021eb21d2b939508b18'
UP='https://raw.githubusercontent.com/pollen-robotics/AmazingHand/'+COMMIT+'/'
DEST=ROOT/'upstream'/'AH_Enhanced_Demo'
ALLOWED={'raw.githubusercontent.com','storage.googleapis.com','download.openmmlab.com'}
CORE={'models/gesture_recognizer.task','models/hand_landmarker.task',
      'assets/victory.jpg','assets/pointing_up.jpg','assets/thumbs_up.jpg','assets/thumbs_down.jpg','assets/pose.jpg'}
ALT={'models/hand_det.onnx','models/hand_pose.onnx','models/person_det.onnx','models/rtmw.onnx'}
def ctx():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()
def get(url,limit):
    if urlparse(url).hostname not in ALLOWED or urlparse(url).scheme!='https':raise ValueError('Unexpected URL: '+url)
    with urlopen(Request(url,headers={'User-Agent':'GestureLab/1.0'}),timeout=60,context=ctx()) as src:
        if urlparse(src.geturl()).scheme!='https' or urlparse(src.geturl()).hostname not in ALLOWED:raise ValueError('Unexpected redirect')
        data=src.read(limit+1)
    if len(data)>limit:raise ValueError('Download too large')
    return data
def path_at(base,name):
    p=PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts:raise ValueError('Unsafe relative path')
    return base.joinpath(*p.parts)
def check(dst,want,algo):
    if not dst.is_file():return False
    b=dst.read_bytes()
    return digest(b,algo)==want
def digest(b,alg):
    if alg=='sha256':return sha256(b).hexdigest()
    return sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def atomic(dst,b):
    dst.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dst.parent,prefix='.fetch_',delete=False) as f:
        f.write(b); tmp=Path(f.name)
    tmp.replace(dst)
def download(item):
    dst,url,want,algo=item
    if check(dst,want,algo):return
    for attempt in range(3):
        try:
            b=get(url,220_000_000 if url.endswith('.zip') else 24_000_000)
            break
        except (OSError,TimeoutError):
            if attempt==2:raise
            time.sleep(1.5*(attempt+1))
    if url.endswith('.zip'):
        import io
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            xs=[x for x in z.infolist() if x.filename.endswith('.onnx') and x.file_size<230_000_000]
            if len(xs)!=1:raise ValueError('Unexpected archive')
            b=z.read(xs[0])
    if digest(b,algo)!=want:raise ValueError('Digest mismatch: '+url)
    atomic(dst,b)
    print('verified',dst.relative_to(ROOT),flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--rtmpose',action='store_true',help='Also obtain published RTMPose / RTMW ONNX resources')
    p.add_argument('--fetch-only',action='store_true',help='Do not regenerate model workspace files')
    p.add_argument('--verify-local',action='store_true',help='Check all selected files without network')
    a=p.parse_args()
    lock=json.loads((ROOT/'sources.lock.json').read_text(encoding='utf-8'))
    media=json.loads((ROOT/'manifests'/'public-sides.json').read_text(encoding='utf-8'))
    upstream=(ROOT/'manifests'/'amazinghand-demo.json').read_bytes()
    sources=json.loads(upstream)
    media += [it for it in lock['files'] if it['file'] in (CORE|(ALT if a.rtmpose else set()))]
    if not CORE <= {it['file'] for it in media}:raise ValueError('Incomplete source lock')
    q=[(path_at(DEST,name),UP+name,dig,'git-blob') for name,dig in sources.items()]
    q += [(path_at(ROOT,d['file']),d['url'],d['sha256'],'sha256') for d in media]
    if a.verify_local:
      wrong=[str(dst.relative_to(ROOT)) for dst,_,want,algo in q if not check(dst,want,algo)]
      if wrong:raise ValueError('Missing resource or digest mismatch: '+', '.join(wrong))
    else:
      with ThreadPoolExecutor(max_workers=8) as pool: list(pool.map(download,q))
    print(f'{len(q)} pinned public inputs verified.',flush=True)
    if not (a.verify_local or a.fetch_only):
        atomic(DEST/'manifest.json',upstream)
        for script,out in [('reach_v2.py','enhanced_workspace.npz'),('thumb_grid.py','flexthumb_grid.npz'),('thumb_grip_grid.py','thumb_grip_sway.npz'),('flexdistal.py','flexthumb_distal_lateral.npz')]:
            dest=ROOT/'models'/out
            if not dest.is_file():subprocess.run([sys.executable,str(ROOT/'launch.py'),Path(script).stem],cwd=ROOT,check=True)
        # Synthetic/public file-only reference used by the range and diagnostic UIs.
        (ROOT/'results').mkdir(exist_ok=True)
        if not (ROOT/'results/v1_target_audit.json').is_file():
            with (ROOT/'results/v1_target_audit.txt').open('w',encoding='utf-8') as f:
                subprocess.run([sys.executable,str(ROOT/'launch.py'),'target_audit'],cwd=ROOT,stdout=f,check=True)
if __name__=='__main__':main()
