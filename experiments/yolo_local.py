from pathlib import Path
import os,hashlib
os.environ['YOLO_CONFIG_DIR']=str(Path(__file__).resolve().parents[1]/'.yolo')
os.environ['YOLO_OFFLINE']='true'
os.environ['YOLO_AUTOINSTALL']='false'
import torch,cv2,numpy as np
from ultralytics.nn import modules as U,tasks
import torch.nn as N
def net(path):
    with open(path,'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!='e60bb8d9a25d61c4b8238c84afe07453fc7daa8f0adfe98d14a58ff2f08c4af3':raise ValueError("Unexpected hand checkpoint hash")
    allowed=[U.C2PSA,N.ModuleList,U.DFL,U.Pose,U.DWConv,U.Attention,U.Concat,tasks.PoseModel,U.Conv,U.block.C3k,N.BatchNorm2d,U.C3k2,N.SiLU,N.Upsample,U.block.PSABlock,U.SPPF,N.Conv2d,N.Identity,N.MaxPool2d,N.Sequential,U.Bottleneck]
    with torch.serialization.safe_globals(allowed):
        data=torch.load(path,map_location='cpu',weights_only=True)
    m=data['model'].float().eval()
    if m.model[-1].kpt_shape[0]!=21:raise ValueError("Not a hand model")
    return m
def forward(m,im):
    h,w=im.shape[:2]
    r=640/max(h,w)
    nw,nh=max(1,round(w*r)),max(1,round(h*r))
    x,y=(640-nw)//2,(640-nh)//2
    inp=np.full((640,640,3),114,np.uint8)
    inp[y:y+nh,x:x+nw]=cv2.resize(im,(nw,nh))
    t=torch.from_numpy(cv2.cvtColor(inp,cv2.COLOR_BGR2RGB).transpose(2,0,1).copy()).float()/255.
    with torch.inference_mode():pred=m(t[None])[0][0].T.numpy()
    d=pred[pred[:,4]>.25]
    if not len(d):return []
    b=d[:,:4].copy();b[:,:2]-=b[:,2:]/2.
    idx=cv2.dnn.NMSBoxes(b.tolist(),d[:,4].tolist(),.25,.45)
    results=[]
    for i in np.asarray(idx).reshape(-1):
        v=d[i,5:].reshape(21,-1);xy=(v[:,:2]-[x,y])/r
        a,c,bw,bh=b[i]
        results.append(dict(kind='hand',xy_px=xy.round(4).tolist(),box_xyxy_px=[float(j) for j in ((a-x)/r,(c-y)/r,(a+bw-x)/r,(c+bh-y)/r)],box_score=float(d[i,4]),keypoint_scores=v[:,2].tolist() if v.shape[1]==3 else [1.0]*21))
    return results
