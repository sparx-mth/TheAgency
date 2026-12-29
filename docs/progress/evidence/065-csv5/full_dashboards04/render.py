import json, re, subprocess, sys
from pathlib import Path
import cv2 as cv
import numpy as np

out = Path(__file__).resolve().parent
root = out.parent
cv.setNumThreads(2)
def read(p): return json.loads(p.read_text())
def thumb(im): return cv.resize(cv.cvtColor(im, cv.COLOR_BGR2GRAY), (80,60), interpolation=cv.INTER_AREA).astype(float)
def text(im,x,y,s,size=.83,color=(240,240,240)):
    cv.putText(im,s,(x,y),cv.FONT_HERSHEY_SIMPLEX,size,color,2,cv.LINE_AA)

def render(d: Path):
    scene,num=d.name.split('_'); key=scene+'/'+num
    rec,=(root/'latest/paired03/run'/scene/'recordings').glob('*')
    m=read(rec/'metrics.json'); assert m['episode_id']==key
    metrics,=(root/'ascent').glob('*/'+key+'/metrics.json'); src=metrics.parent
    ident=read(src/'identity.json'); assert read(metrics)['success']
    assert ident['episode_id']==key and ident['target']==m['target_category']
    native,=(src/'video' if (src/'video').exists() else src).glob('*.mp4')
    rows=[read(d/(a+'.json')) for a in ('ours','ascent')]
    actions=['STOP','MOVE_FORWARD','TURN_LEFT','TURN_RIGHT','LOOK_UP','LOOK_DOWN']
    trace=re.findall(r'Env: 0 \| Step: (\d+) .*?Action: (\d+)',(src/'run.log').read_text())
    assert [int(i) for i,_ in trace]==list(range(len(rows[1])))
    logs=[[json.loads(l)['decision']['action'] for l in (rec/'steps.jsonl').open()], [actions[int(l)] for _,l in trace]]
    if (src/'actions.txt').exists():
        assert logs[1]==[actions[int(l)] for l in (src/'actions.txt').read_text().splitlines()]
    caps=[cv.VideoCapture(str(p)) for p in (rec/'video.mp4',native)]
    coords=[]; views=[]; scores=[]
    for side,r in enumerate(rows):
        assert [v['step'] for v in r]==list(range(len(r))) and [v['action'] for v in r]==logs[side]
        assert int(caps[side].get(7))==len(r)+(2 if not side else -1)
        coords.append(np.array([[v['pose']['x'],-v['pose']['y']] for v in r]))
        views.append([d/('ascent' if side else 'ours')/f'{i:04}.png' for i in range(len(r))])
    assert np.allclose(coords[0][0],coords[1][0],atol=.001)
    allxy=np.vstack(coords); center=(allxy.min(0)+allxy.max(0))/2
    paths=[np.rint((xy-center)*295/max(1,np.ptp(allxy,axis=0).max())+np.array([190,180])).astype('int32') for xy in coords]
    refs=[[thumb(cv.imread(str(p))) for p in seq] for seq in views]
    total=max(map(len,rows)); dest=out/(d.name+'.mp4')
    last: dict[int,np.ndarray]={}
    cams: dict[int,np.ndarray]={}
    proc=subprocess.Popen('ffmpeg -nostdin -n -v error -f rawvideo -pix_fmt bgr24 -s 3840x1440 -r 4 -i - -c:v libx264 -preset veryfast -crf 16 -pix_fmt yuv420p -movflags +faststart'.split()+[str(dest)],stdin=subprocess.PIPE)
    try:
        for t in range(total):
            frame=np.full((1440,3840,3),(29,22,17),np.uint8)
            for side,(x,w,title,color) in enumerate([(0,1600,'ObjectNav  /  pruning OFF',(245,202,90)),(1616,2224,'ASCENT  /  end-to-end',(145,235,119))]):
                r=rows[side]; j=min(t,len(r)-1); v=r[j]; active=t<len(r)
                if active:
                    image=cv.imread(str(views[side][j])); assert image is not None
                    cams[side]=image
                    if j>=side:
                        ok,img=caps[side].read(); assert ok
                        tile=img[52:506,:606] if side else img[40:520,:640]
                        a=thumb(tile); errors=[round(float(np.abs(a-refs[side][k]).mean()),2) if 0<=k<len(r) else None for k in (j-1,j,j+1)]
                        scores.append(dict(side=title,t=t,native=j-side,action=v['action'],mae_prev_current_next=errors))
                        h=round(img.shape[0]*w/img.shape[1]); last[side]=cv.resize(img,(w,h),interpolation=cv.INTER_AREA)
                text(frame,x+18,38,title+'   |   '+key+'   |   '+ident['target'],1,color)
                status=f"t={j}    {v['action']}    {v['phase']}" if active else f"ENDED  /  held at t={j}  /  "+('SUCCESS' if side or m['success'] else 'FAILURE')
                text(frame,x+18,83,f'{status}     |     {j+1}/{len(r)}     |     DTG {v["dtg_m"]:.2f} m',.91)
                if side in last:
                    h=len(last[side]); y=100+(960-h)//2; frame[y:y+h,x:x+w]=last[side]
                else:
                    frame[150:990,x+20:x+1140]=cv.resize(cams[side],(1120,840))
                    text(frame,x+1180,490,'RESET   /   pre-action observation',1,color)
                    text(frame,x+1180,548,'Native map and segmentation not saved at t=0.')
                    text(frame,x+1180,598,'Full dashboard starts at t=1.')
                frame[1070:1430,x+12:x+492]=cv.resize(cams[side],(480,360),interpolation=cv.INTER_AREA)
                p=paths[side][:j+1]+[x+500,1070]; cv.polylines(frame,[p],False,color,4,cv.LINE_AA); cv.circle(frame,p[0],8,(255,255,255),2); cv.circle(frame,p[-1],6,color,-1)
                text(frame,x+895,1140,'PRE-ACTION   /   '+('captured' if side and ident['new_reference'] else 'pose replay'),.85,color)
                text(frame,x+895,1200,'Trail from reset   |   shared scale')
                text(frame,x+895,1260,f"Path {v['path_m']:.2f} m    |    global t={t}")
                text(frame,x+895,1320,'4 decisions / second   |   zero-based t')
                if side: text(frame,x+895,1380,'Native text retained; VLM captions may lag one decision.',.72)
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close(); assert proc.wait()==0
        for c in caps: c.release()
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(dest)]))['streams'][0]
    assert int(probe['nb_frames'])==total and float(probe['duration'])==total/4
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(dest),'-f','null','-'],check=True)
    with dest.with_suffix('.json').open('x') as f: json.dump(dict(frames=total,seconds=total/4,checks=scores),f,indent=2)
    print(key,total,total/4,flush=True)

for folder in sorted((root/'continuation03/aligned').glob('*_*')):
    if not sys.argv[1:] or folder.name in sys.argv[1:]: render(folder)


