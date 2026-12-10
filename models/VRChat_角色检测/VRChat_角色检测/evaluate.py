from pathlib import Path
import numpy as np, json,sys,zipfile,cv2
from baseline import detect
def gt(k):
 return [np.array([x-w/2,y-h/2,x+w/2,y+h/2])*[2526,1321,2526,1321] for _,x,y,w,h in np.loadtxt('labels/'+k+'.txt',ndmin=2)]
def iou(a,b):
 l,t,r,d=np.maximum(a[:2],b[:2]).tolist()+np.minimum(a[2:4],b[2:4]).tolist()
 area=max(0,r-l)*max(0,d-t)
 return area/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area+1e-9)
def match(k,pred,thr):
 left=gt(k);tp=[];fp=[]
 for b in sorted(pred,key=lambda x:-x[4]):
  if b[4]<thr:continue
  scores=[iou(b,g) for g in left]
  if max(scores,default=0)>=.5:
   left.pop(int(np.argmax(scores)));tp.append(b)
  else:fp.append(b)
 return tp,fp,left
def stats(d,thr):
 t,f,n=np.sum([[len(x) for x in match(k,v,thr)] for k,v in d.items()],axis=0)
 return [int(t),int(f),int(n),round(t/max(1,t+f),4),round(t/(t+n),4),round(2*t/(2*t+f+n),4)]
def score(name,d):
 print(name,len(d),'TP FP FN precision recall F1')
 for thr in [.05,.1,.15,.2,.25,.3,.35,.4,.5]:
  print(thr,*stats(d,thr))
def get(tag,s):
 p=Path(f'{tag}_{s}.json')
 if not p.exists():
  files=sorted(Path('images').glob('*.png'))
  if tag.startswith('fold'):files=files[int(tag[-1])::3]
  w=next(Path('runs').rglob(tag+'/weights/last.pt'))
  p.write_text(json.dumps(detect(w,files,s)))
 return json.loads(p.read_text())
if __name__=='__main__':
 for tag in sys.argv[1:]:
  if tag.startswith('base'):score(tag,json.loads(Path(tag+'.json').read_text()));continue
  for s in [832,1280,1600]:
   if tag=='oof':
    d={k:v for i in range(3) for k,v in get(f'fold{i}',s).items()}
    Path(f'oof_{s}.json').write_text(json.dumps(d))
   else:d=get(tag,s)
   score(f'{tag}_{s}',d)
