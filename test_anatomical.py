from pathlib import Path
from anatomical import canonical,display,annotate_sides,HandSelector
from hand_sim import Hand,SIDES,BASE
import engine as gl,cv2,numpy as np,json,hashlib,inspect,side_v1,side_v2
out=BASE/'results';src=BASE/'assets/side'
for program in [side_v1,side_v2]:
    code=inspect.getsource(program.main)
    assert 'cv2.flip(' not in code
    assert code.index('frame=canonical(frame,driver)')<code.index("gl.run(frame,'gesture')")<code.index('annotate_sides(gl.annotate(')
summary=[];samples={}
for p in sorted(src.glob('*hands*.jpg')):
    side=p.stem.split('_')[0].capitalize()
    opposite='Right' if side=='Left' else 'Left'
    raw=gl.read_image(p)
    for key in ['gesture','landmark']:
        for is_flipped,driver,expected in [(False,False,side),(True,False,opposite),(True,True,side)]:
            direct=canonical(cv2.flip(raw,1) if is_flipped else raw,driver)
            data=gl.run(direct,key)
            rows=data['targets']
            assert len(rows)==2 and all(r['side_raw']==expected and r['side_score']>.8 for r in rows)
            if not is_flipped and key=='gesture' and 'rotated' not in p.stem:
                pic=annotate_sides(gl.annotate(direct,data),rows)
                cv2.imwrite(str(out/('public_'+p.name)),pic)
                samples[side]=rows[0]
            for mirrored in (False,True):
                router=HandSelector()
                for _ in range(4):
                    actual,chosen,_=router.choose([rows[0]])
                assert actual==expected and len(chosen)==1
                preview=annotate_sides(gl.annotate(direct,data),rows,mirrored)
                assert router.side==expected and len(rows)==2 and all(r['side_raw']==expected for r in rows)
            summary.append(dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),engine=key,flipped=is_flipped,driver=driver,expected=expected,detected=[r['side_raw'] for r in rows],confidence=[round(r['side_score'],3) for r in rows]))
mats={}
for side in SIDES:
    hand=Hand(side)
    # Validate actual XML and thumb location, not just a Python string.
    wrist=hand.m.body(side[0].lower()+'_wrist_interface')
    assert wrist.id>=0
    assert (hand.tips()[3,1]>0)==(side=='Right')
    hand.renderer();hand.cfg.update(hand.cfg.q.copy())
    rgb=hand.view()
    mats[side]=dict(thumb_y_mm=float(hand.tips()[3,1]*1000),wrist=wrist.name)
    cv2.imwrite(str(out/('public_model_'+side+'.png')),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    hand.close()
router=HandSelector()
for side in ('Left','Right','Left'):
    for i in range(4):result,chosen,_=router.choose([samples[side]])
    assert result==side and len(chosen)==1
    result,chosen,_=router.choose([samples['Left'],samples['Right']])
    assert result==side and len(chosen)==2
    assert not router.choose([samples[side]]*2)[1]
    assert not router.choose([])[1]
for side in SIDES:
    router.set(side)
    assert router.choose([samples[side]])[0]==side
    assert not router.choose([samples['Left' if side=='Right' else 'Right']])[1]
(out/'anatomical_tests.json').write_text(json.dumps(dict(input_tests=summary,models=mats),indent=2))
print('PASS',len(summary),'runs,',len(summary)*2,'observed hands; anatomically correct, mirrored and corrected driver; geometry',mats)
