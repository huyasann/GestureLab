"""Pure drawing for the V1 audit. This does not alter sim state."""
from hand_sim import np
import cv2

# Raw human (cyan), mapped before floor (orange), after floor (lavender),
# sent through temporal filter (red), simulated actual (green). BGR:
STAGES=[
    ('local','HUMAN PALM', (242,230,76)),
    ('adjusted','MAPPED / BEFORE CLIP',(85,185,255)),
    ('clamped','AFTER CLIP',(255,163,199)),
    ('sent','RED / SENT TO IK',(116,130,255)),
    ('actual','ACTUAL TIP',(118,246,145)),
]
NAMES=['INDEX','MIDDLE','RING','THUMB']
def text(img, label, x,y, color=(234,232,226), sz=.49):
    cv2.putText(img,label,(x,y),cv2.FONT_HERSHEY_SIMPLEX,sz,color,1,cv2.LINE_AA)
def draw(panel,s,selected):
    panel[:]=(32,25,21)
    text(panel,'V1  /  TARGET DIAGNOSTICS   (mm)     1 - 4 select a finger',14,26,(120,248,161),.66)
    chosen=selected%4
    for label,x in [('FINGER',14),('HUM X',110),('MAP X',194),('CLIP X',285),('RED X',373),('TIP X',460),('X CUT',545),('IK ERR',632),('LIMIT',724)]:
        text(panel,label,x,59,sz=.46)
    if s is None or s['sent'] is None:
        text(panel,'Waiting for a valid tracked hand. No current target; 3D holds last pose.',14,95)
    else:
        for i,name in enumerate(NAMES):
            y=90+i*32
            if i==chosen:cv2.rectangle(panel,(6,y-21),(804,y+8),(56,41,40),-1)
            text(panel,name,14,y,sz=.48)
            for (key,_,c),x in zip(STAGES,[110,194,285,373,460]):
                text(panel,f'{s[key][i,0]*1000:+.1f}',x,y,c)
            dx=s['delta'][i,0]
            text(panel,f'{dx:.1f}',545,y,(93,174,255) if dx>.05 else (155,159,151))
            text(panel,f"{s['error_mm'][i]:.1f}",632,y,(93,174,255) if s['error_mm'][i]>5 else (118,246,145))
            text(panel,f"{s['margin_deg'][i]:.1f}d",724,y,(93,174,255) if s['margin_deg'][i]<.5 else (155,159,151))
    text(panel,'X = palm normal. X CUT = amount of X clipped.  IK ERR = 3D tip distance to red.',14,226,(185,183,177),.43)
    text(panel,'LIMIT = nearest motor joint limit (degrees remaining), not proof a 3D target is reachable.',14,246,(185,183,177),.42)
    # Independent X,Z orthographic slice, not the MuJoCo camera. Always scale X/Z equally.
    x0,y0,ww,hh=860,47,370,220
    cv2.rectangle(panel,(x0,y0),(x0+ww,y0+hh),(25,20,18),-1)
    text(panel,NAMES[chosen]+'   /   SIDE X-Z VIEW',x0,29,(120,248,161),.55)
    if s is None or s['sent'] is None:return
    points=np.array([s[key][chosen]*1000 for key,_,_ in STAGES])
    # Fixed standard axes, expand only when a legitimately large raw pose would exit.
    xlo=min(-105,10*np.floor(points[:,0].min()/10)-10)
    xhi=max(105,10*np.ceil(points[:,0].max()/10)+10)
    zlo=min(-5,10*np.floor(points[:,2].min()/10)-10)
    zhi=max(200,10*np.ceil(points[:,2].max()/10)+10)
    k=min((ww-22)/(xhi-xlo),(hh-28)/(zhi-zlo))
    mx=(xhi+xlo)/2;mz=(zhi+zlo)/2
    def p(x,z):return (round(x0+ww/2+(x-mx)*k),round(y0+hh/2-(z-mz)*k))
    for tx in range(int(np.ceil(xlo/25))*25,int(xhi)+1,25):
        a,b=p(tx,zlo),p(tx,zhi)
        cv2.line(panel,a,b,(62,53,48) if tx else (96,88,76),1,cv2.LINE_AA)
        if tx%50==0:text(panel,str(tx),a[0]-10,a[1]+15,(156,152,146),.38)
    for tz in range(int(np.ceil(zlo/25))*25,int(zhi)+1,25):
        a,b=p(xlo,tz),p(xhi,tz)
        cv2.line(panel,a,b,(62,53,48) if tz else (96,88,76),1,cv2.LINE_AA)
        if tz%50==0:text(panel,str(tz),x0+5,a[1]-2,(156,152,146),.38)
    if chosen<3:
        cv2.line(panel,p(-22,zlo),p(-22,zhi),STAGES[2][2],1,cv2.LINE_AA)
        text(panel,'-22',p(-22,zhi)[0]-11,p(-22,zhi)[1]+12,STAGES[2][2],.36)
    pos=[p(x,z) for x,_,z in points]
    for i in range(1,len(pos)):
        cv2.line(panel,pos[i-1],pos[i],(117,106,106),1,cv2.LINE_AA)
    for radius,j in zip([12,10,8,6,3],range(5)):
        cv2.circle(panel,pos[j],radius,STAGES[j][2],2 if j<4 else -1,cv2.LINE_AA)
    text(panel,'X',x0+ww-16,y0+hh-5,sz=.40)
    text(panel,'Z',x0+5,y0+14,sz=.40)
    legend_x=14
    for (_,label,c), width in zip(STAGES,[144,208,141,184,146]):
        cv2.circle(panel,(legend_x+3,276),4,c,-1,cv2.LINE_AA)
        text(panel,label,legend_x+13,280,c,.45)
        legend_x+=width
