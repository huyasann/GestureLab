"""Anatomical routing only. Independent of gesture/kinematic mapping."""
import cv2
class HandSelector:
    def __init__(self):
        self.mode='Auto';self.side='Right';self.candidate=None;self.streak=0;self.acquired=False
    def set(self,mode):
        if mode not in ('Left','Right','Auto'):raise ValueError
        self.mode=mode;self.candidate=None;self.streak=0;self.acquired=False
    def choose(self,rows):
        valid=[r['side_raw'] for r in rows if r.get('side_raw') in ('Left','Right') and r.get('side_score',0)>=.80]
        was=self.side
        if self.mode!='Auto':
            self.side=self.mode
            self.acquired=valid.count(self.side)==1
        elif len(valid)==1:
            if valid[0]==self.candidate:self.streak+=1
            else:self.streak=1;self.candidate=valid[0]
            if self.streak>=4:
                self.side=self.candidate;self.acquired=True
            elif valid[0]!=self.side:self.acquired=False
        else:
            self.streak=0;self.candidate=None
            self.acquired=self.acquired and valid.count(self.side)==1
        if self.mode=='Auto' and not self.acquired:
            return self.side,[],was!=self.side
        return self.side,rows if valid.count(self.side)==1 else [],was!=self.side
def canonical(raw,pre_mirrored=False):
    # Only for drivers producing a mirrored frame. Do not swap labels as well.
    return cv2.flip(raw,1) if pre_mirrored else raw
def display(bgr,mirror=False):
    # Only the preview. No display pixels are consumed by recognition or IK.
    return cv2.flip(bgr,1) if mirror else bgr
def annotate_sides(bgr,rows,mirror=False):
    out=display(bgr,mirror)
    h,w=out.shape[:2]
    for r in rows:
        x,y=r['xy_px'][0]
        x=w-1-x if mirror else x
        a=max(4,min(int(x)-46,w-139));b=max(29,min(int(y)+27,h-8))
        color=(152,235,88) if r['side_raw']=='Right' else (245,211,91)
        if r['side_score']<.80:color=(160,160,160)
        cv2.rectangle(out,(a-3,b-21),(a+126,b+5),(35,26,15),-1)
        cv2.putText(out,"%s %d%%"%(r['side_raw'].upper(),round(r['side_score']*100)),(a,b),cv2.FONT_HERSHEY_SIMPLEX,.59,color,2,cv2.LINE_AA)
    return out
