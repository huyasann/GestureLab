"""Check that the current installation is reproducible, with no network, camera or serial use."""
from pathlib import Path
from hashlib import file_digest,sha1
import json,sys
from project_paths import BASE as base
def check():
    lock=json.loads((base/'sources.lock.json').read_text())
    for item in lock['files']:
        p=base/item['file']
        if item['url'].startswith('local:'):continue
        with p.open('rb') as f:
            if file_digest(f,'sha256').hexdigest()!=item['sha256']:raise ValueError(str(p))
    top=base/'upstream/AH_Enhanced_Demo'
    sources=json.loads((top/'manifest.json').read_text())
    for name,oid in sources.items():
        b=(top/name).read_bytes()
        if sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()!=oid:raise ValueError(name)
    import numpy as np
    with np.load(base/'models/enhanced_workspace.npz',allow_pickle=False) as z:
        for side in ('Right','Left'):
            if z[side].shape!=(9,7,4,3) or not np.isfinite(z[side]).all():raise ValueError('invalid workspace')
    print('Verified',len(lock['files'])-1,'external resources,',len(sources),'upstream files and left/right workspace arrays')
if __name__=='__main__':check()
