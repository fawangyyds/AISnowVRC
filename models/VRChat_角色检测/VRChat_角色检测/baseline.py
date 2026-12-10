from pathlib import Path
import json, numpy as np, cv2
from ultralytics import YOLO
def detect(weights,files,size=1280,conf=.015,device=0):
 m=YOLO(str(weights))
 out={}
 for j in range(0,len(files),6):
  batch=files[j:j+6]
  arr=[cv2.imdecode(np.fromfile(str(p),dtype=np.uint8),1) for p in batch]
  for p,r in zip(batch,m.predict(arr,imgsz=size,conf=conf,iou=.52,classes=[0],device=device,half=device!='cpu',verbose=False)):
   out[p.stem]=r.boxes.data.cpu().tolist()
 return out
if __name__=='__main__':
 files=sorted(Path('images').glob('*.png'))
 for s in (640,1280):
  d=detect('yolov8m-worldv2.pt',files,s)
  Path(f'base{s}.json').write_text(json.dumps(d))
  print(s,len(d),[sum(b[4]>=t for v in d.values() for b in v) for t in [.05,.1,.25,.4]])
