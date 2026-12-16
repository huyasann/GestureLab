"""Run real MP/IK/render with public hands, without opening any camera."""
from pathlib import Path
import engine, cv2, sys, numpy as np
import side_v1, side_v2
from unittest.mock import patch
from project_paths import BASE as base
samples={}
for name in ('left_hands','right_hands'):
    f=engine.read_image(base/'assets'/'side'/(name+'.jpg'))
    samples[name.split('_')[0].capitalize()]=(f[:,:360] if name=='left_hands' else f[:,360:]).copy()
class Feed:
    def __init__(self):self.i=0
    def isOpened(self):return True
    def getBackendName(self):return 'PUBLIC_TEST'
    def read(self):
        self.i+=1
        return True,samples['Left' if self.i<=13 else 'Right'].copy()
    def release(self):pass
for ver in (side_v1,side_v2):
    feed=Feed(); statuses=[]
    def wait(_):
        if feed.i>=26:return ord('q')
        if feed.i in (8,21):return ord('m')
        return -1
    def display(_,img):
        if feed.i in (7,12,20,25):
            cv2.imwrite(str(base/'results'/('lr_'+ver.__name__+'_'+str(feed.i)+'.png')),img)
    def log(v):statuses.append(v)
    track=[]
    def put(im,text,*a,**kw):
        if 'MODEL' in text: track.append((feed.i,text))
        original(im,text,*a,**kw)
    original=ver.put
    with patch.object(cv2,'VideoCapture',return_value=feed),patch.object(cv2,'namedWindow'),patch.object(cv2,'resizeWindow'),patch.object(cv2,'imshow',display),patch.object(cv2,'getWindowProperty',return_value=1),patch.object(cv2,'waitKey',wait),patch.object(ver,'put',put),patch.object(ver,'state',log),patch.object(sys,'argv',['test','--noop']):
        # no camera or desktop window, skip live window mutex only in this isolated test fixture
        import ctypes
        with patch.object(ctypes.windll.user32,'FindWindowW',return_value=0):ver.main()
    print(ver.__name__,statuses[-1],track[6],track[11],track[19],track[24])
    assert all('LEFT MODEL' in track[i][1] for i in (6,11))
    assert all('RIGHT MODEL' in track[i][1] for i in (19,24))
    assert 'solved=0' not in statuses[-1]