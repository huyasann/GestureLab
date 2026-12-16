import torch, numpy as np
from torch.nn import functional as F
from pathlib import Path
class ConfigDict(dict):
    pass
def state(p):
    # Tensor-only import; config metadata becomes inert local data.
    allowed=[np.ndarray,np.dtype,(np._core.multiarray._reconstruct,'numpy.core.multiarray._reconstruct'),(ConfigDict,'mmengine.config.config.ConfigDict')]
    allowed+=[getattr(np.dtypes,f'{x}DType') for x in ('Float32','Float64','Int64','Int32','UInt8','UInt16','Bool')]
    with torch.serialization.safe_globals(allowed):
        obj=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
    return obj.get('state_dict',obj)

import cv2,hashlib
def load(path):
    with open(path,'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!='7b65f896508346f8b8fa7f82449082fcf801c811b8b122cf9fc446f6125a4ec0':raise ValueError('Sapiens checkpoint hash mismatch')
    sd=state(path)
    return {k:v for k,v in sd.items() if isinstance(v,torch.Tensor)}
@torch.inference_mode()
def infer(sd,frame,box):
    x1,y1,x2,y2=box
    cx,cy=(x1+x2)/2,(y1+y2)/2
    scale=1.25*max((x2-x1)/768,(y2-y1)/1024)
    ox,oy=cx-384*scale,cy-512*scale
    warp=np.array([[1/scale,0,-ox/scale],[0,1/scale,-oy/scale]],np.float32)
    patch=cv2.warpAffine(frame,warp,(768,1024))
    rgb=cv2.cvtColor(patch,cv2.COLOR_BGR2RGB).astype('float32')
    rgb=(rgb-np.array([123.675,116.28,103.53],np.float32))/np.array([58.395,57.12,57.375],np.float32)
    a=torch.from_numpy(rgb.transpose(2,0,1).copy())[None]
    def params(key):
        return sd[key+'.weight'],sd.get(key+'.bias')
    def ln(a,key):return F.layer_norm(a,(1024,),*params(key),eps=1e-6)
    def fc(a,key):return F.linear(a,*params(key))
    a=F.conv2d(a,*params('backbone.patch_embed.projection'),stride=16,padding=2).flatten(2).transpose(1,2)
    a=a+sd['backbone.pos_embed']
    for i in range(24):
        pre=f'backbone.layers.{i}.'
        k=fc(ln(a,pre+'ln1'),pre+'attn.qkv').view(1,3072,3,16,64).permute(2,0,3,1,4)
        y=F.scaled_dot_product_attention(k[0],k[1],k[2]).transpose(1,2).reshape(1,3072,1024)
        a=a+fc(y,pre+'attn.proj')
        y=F.gelu(fc(ln(a,pre+'ln2'),pre+'ffn.layers.0.0'))
        a=a+fc(y,pre+'ffn.layers.1')
    a=ln(a,'backbone.ln1').transpose(1,2).reshape(1,1024,64,48)
    for ix in [0,3]:
        a=F.silu(F.instance_norm(F.conv_transpose2d(a,*params(f'head.deconv_layers.{ix}'),stride=2,padding=1)))
    for ix in [0,3]:
        a=F.silu(F.instance_norm(F.conv2d(a,*params(f'head.conv_layers.{ix}'))))
    maps=F.conv2d(a,*params('head.final_layer'))[0].flatten(1)
    scores,ids=maps.max(dim=1)
    xs,ys=ids%192,ids//192
    xy=torch.stack((xs*scale*768/191+ox,ys*scale*1024/255+oy),dim=1)
    return xy.numpy(),scores.numpy()
