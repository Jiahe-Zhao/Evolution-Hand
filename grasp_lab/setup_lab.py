"""Run inside grasp_lab on macOS or Linux after installing requirements-morphlab.txt."""
import sys,os,subprocess,json,gzip,shutil
from pathlib import Path
import mujoco,experience
root=Path(mujoco.__file__).parent
lib=root/(f'libmujoco.{mujoco.__version__}.dylib' if sys.platform=='darwin' else f'libmujoco.so.{mujoco.__version__}')
subprocess.run([os.getenv('CC','cc'),'-O3','-fPIC','-shared','-I',str(root/'include'),'../morphlab/p33rr.c',str(lib),f'-Wl,-rpath,{root}','-lm','-o','rr.so'],check=True)
Path('runs').mkdir(exist_ok=True)
for d in ['p41','p42d']:
 dest=Path('results')/d
 dest.mkdir(exist_ok=True,parents=True)
 for p in (Path('../results')/d).glob('H*.xml' if d=='p41' else 'summary.csv'):
  shutil.copyfile(p,dest/p.name)
with gzip.open('seed.json.gz') as f:data=json.load(f)
with experience.connect() as db:
 for name in ('grasps','failures'):
  for row in data[name]:
   db.execute('INSERT OR IGNORE INTO '+name+' VALUES(?,?,?,?,?)',row)
   if tuple(row)!=db.execute('SELECT * FROM '+name+' WHERE id=?',(row[0],)).fetchone():
    raise RuntimeError('Seed conflict. Use an empty runs directory.')
print('ready',experience.stats())
