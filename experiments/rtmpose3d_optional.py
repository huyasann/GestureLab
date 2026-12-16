"""Separate optional OpenMMLab environment only. Does not run as part of GUI."""
from pathlib import Path
import sys
from project_paths import BASE as base
for pkg in ('mmcv','mmengine','mmpose','mmdet'):
    from importlib.util import find_spec
    if not find_spec(pkg):sys.exit('Missing optional backend '+pkg+'; see README.md. Main RTMW3D-X is already available via Start.cmd.')
import cv2,numpy as np
sys.path.insert(0,str(base/'upstream/rtmpose3d'))
from rtmpose3d import RTMPose3DInference
model=RTMPose3DInference(model_size='l',device='cpu',cache_dir=str(base/'models'))
res=model(cv2.imread(str(base/'assets/pose.jpg')))
np.savez(base/'results/rtmpose3d_optional.npz',**{k:res[k] for k in ('keypoints_2d','keypoints_3d','scores')})
print(res['keypoints_3d'].shape)