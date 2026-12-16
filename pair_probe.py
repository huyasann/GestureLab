from pair_hand import *
for s in SIDES:
 h=PairHand(s)
 a=[];lo=[]
 for a1 in np.linspace(0,1,11):
  for _ in range(45):
   r=h.drive(motor_targets(s,np.full(4,a1)),1/30)
   assert r=='OK',(s,a1,r)
  a.append(h.tips().copy()*1000);lo.append(angle(h))
 a=np.array(a)
 print(s,'span',np.ptp(a,axis=0).round(2),'end dZ', (a[-1,:,2]-a[0,:,2]).round(1),'thumb',np.round(lo,1),'closed',closure(h))
