import json,datetime,os
from pathlib import Path
W=Path(__file__).resolve().parent.parent
def read(f):
    return json.loads((W/f).read_text()) if (W/f).is_file() else {}
s=read("status.json")
print(datetime.datetime.now().strftime("%F %T"),s.get("stage"),"PID",s.get("pid"),"controller_alive",Path("/proc",str(s.get("pid"))).is_dir())
print("Qwen3.5-4B dual-v1, GPUs 0/1/2/3/4/5",s)
if (W/'prepared.json').exists():print("Prepared",read("prepared.json"))
elif (W/'logs/prepare.log').exists():print((W/'logs/prepare.log').read_text()[-500:])
print("Active workers",[pid for pid in s.get("workers",[]) if Path(f"/proc/{pid}").exists()])
if s.get("error"):print(s["error"][-600:])
z=read("sft/progress.json")
if z:
    ck=sorted(d.name for d in (W/'sft/checkpoints').glob('step_*') if (d/'optimizer.pt').is_file())
    print("SFT %d / %d, mean loss %.5f, last step %.5f, checkpoint %s"%(z['updates'],z['total_updates'],z['mean_loss'],z['step_loss'],ck[-1] if ck else '-'))
for i in range(1,5):
    d=W/'src/opd'/f'round_{i:03d}'
    if not d.exists():break
    print("OPD",i,*(f'{k} {len(list((d/"cache"/k).glob("*.json")))}/{n}' for k,n in [('rollout',100),('fit',1000),('check',1000)]))
    m=read(d/'manifest.json')
    if m:print("  accepted_rules",m['accepted_rules'],"pages",m['selected'],"updates",m['fit']['updates'],"loss",m['fit']['mean_loss'],"adapter",m['output_adapter'])
