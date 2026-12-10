from pathlib import Path
import os,sys,shutil,json,gc
os.environ['YOLO_OFFLINE']='true'
import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import WorldModel
from ultralytics.models.yolo.detect import DetectionTrainer
class AvatarTrainer(DetectionTrainer):
 def get_model(self,cfg=None,weights=None,verbose=True):
  m=WorldModel('yolov8m-worldv2.yaml',nc=1,verbose=False)
  m.load(weights)
  assert weights.names[0]=='person'
  m.txt_feats=weights.txt_feats[:,:1,:].clone().float().cpu()
  return m
 def preprocess_batch(self,batch):
  batch=super().preprocess_batch(batch)
  batch['txt_feats']=self.model.txt_feats.to(self.device).expand(batch['img'].shape[0],-1,-1)
  return batch
def train(tag,trainids,valids,epochs=30,smoke=False):
 p=Path('dataset' if not smoke else 'smoke').resolve()
 for folder in ('images','labels'): (p/folder).mkdir(parents=True,exist_ok=True)
 for i in set(trainids+valids):
  f=Path(f'images/{i:02}.png'); dest=p/'images'/f.name
  if not dest.exists(): os.link(f,dest)
  l=p/'labels'/f'{i:02}.txt'
  if smoke:l.write_text('0 0.5 0.5 0.1 0.3\n')
  else:shutil.copyfile(Path('labels')/l.name,l)
 for split,ids in [('train',trainids),('val',valids)]:
  (p/f'{tag}_{split}.txt').write_text(''.join(f'./images/{i:02}.png\n' for i in ids))
 y=p/f'{tag}.yaml'
 y.write_text(f'path: {p.as_posix()}\ntrain: {tag}_train.txt\nval: {tag}_val.txt\nnames: [avatar]\n',encoding='utf8')
 model=YOLO('yolov8m-worldv2.pt')
 model.train(trainer=AvatarTrainer,data=str(y),epochs=epochs,batch=6,imgsz=832,device=0,workers=0,cache='ram',freeze=10,amp=True,optimizer='AdamW',lr0=.00035,lrf=.08,warmup_epochs=2,nbs=12,mosaic=.65,close_mosaic=6,scale=.42,translate=.12,hsv_v=.48,plots=False,project=str(Path('runs').resolve()),name=tag,exist_ok=True,verbose=False,val=False,save=False,seed=42)
 del model
 gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
 if 'smoke' in sys.argv: train('trial',list(range(6)),[6,7],1,True)
 else:
  ids=list(range(55))
  for tag in sys.argv[1:] or ['fold0','fold1','fold2','final']:
   val=[i for i in ids if i%3==int(tag[-1])] if tag!='final' else ids
   train(tag,[i for i in ids if i not in val] if tag!='final' else ids,val)

