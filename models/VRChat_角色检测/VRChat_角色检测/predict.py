from pathlib import Path
import argparse,json,cv2,torch,numpy as np
from baseline import detect
root=Path(__file__).resolve().parent
if __name__=='__main__':
 a=argparse.ArgumentParser()
 a.add_argument('source',type=Path,nargs='?',default=root/'images')
 a.add_argument('--output',type=Path,default=root/'predictions')
 a.add_argument('--weights',type=Path,default=root/'avatar.pt')
 a.add_argument('--size',type=int,default=1280)
 a.add_argument('--conf',type=float,default=.35)
 args=a.parse_args()
 files=sorted([p for p in args.source.iterdir() if p.suffix.lower() in ['.png','.jpg','.jpeg','.webp','.bmp']]) if args.source.is_dir() else [args.source]
 if not files:raise ValueError('No images found')
 if len(set(p.stem for p in files))!=len(files):raise ValueError('Use unique file stems')
 args.output.mkdir(exist_ok=True,parents=True)
 total=0
 for i in range(0,len(files),60):
  batch=files[i:i+60]
  data=detect(args.weights,batch,args.size,args.conf,0 if torch.cuda.is_available() else 'cpu')
  for p in batch:
   b=data[p.stem];total+=len(b)
   im=cv2.imdecode(np.fromfile(str(p),dtype=np.uint8),1)
   for x,y,r,d,c,_ in b:
    x,y,r,d=map(round,(x,y,r,d))
    cv2.rectangle(im,(x,y),(r,d),(60,235,120),3)
    cv2.putText(im,f'{c:.2f}',(x,max(24,y-6)),0,.8,(60,235,120),2,cv2.LINE_AA)
   cv2.imencode('.jpg',im,[1,94])[1].tofile(str(args.output/(p.stem+'.jpg')))
   (args.output/(p.stem+'.json')).write_text(json.dumps(b,indent=2))
   print(p.name,len(b))
 print('Total detections:',total)

