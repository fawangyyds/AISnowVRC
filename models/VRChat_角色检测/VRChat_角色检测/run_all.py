from pathlib import Path
import time,subprocess,sys
while not all(Path(f'labels/{i:02}.txt').exists() for i in range(55)):time.sleep(2)
time.sleep(1)
for tag in ['fold0','fold1','fold2','final']:
 with open(tag+'.log','w') as f:subprocess.run([sys.executable,'-u','train.py',tag],stdout=f,stderr=subprocess.STDOUT,check=True)
 with open('scores.log','a') as f:subprocess.run([sys.executable,'-u','evaluate.py',tag],stdout=f,stderr=subprocess.STDOUT,check=True)
