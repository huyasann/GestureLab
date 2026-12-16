from pathlib import Path
import engine as e,cv2
for key in ['gesture','landmark']:
 for p in sorted(Path('assets/side').glob('*hands*.jpg')):
  img=e.read_image(p)
  for flip in [0,1]:
   data=e.run(cv2.flip(img,1) if flip else img,key)
   print(key,p.name,'FLIPPED' if flip else 'AS-IS',[(x['side_raw'],round(x['side_score'],3),round(x['xy_px'][0][0]),x.get('gesture')) for x in data['targets']],flush=True)