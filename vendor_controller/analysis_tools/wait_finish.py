from pathlib import Path
import time,json,subprocess,sys
root=Path(__file__).resolve().parents[1]
while True:
    p=root/'fresh_validation/aggregate.json'
    try:done=p.exists() and json.loads(p.read_text('utf8'))['complete']
    except json.JSONDecodeError:done=False
    if done:break
    time.sleep(5)
subprocess.run([sys.executable,str(root/'analysis_tools/finish_scheduler.py')],cwd=root,check=True)
