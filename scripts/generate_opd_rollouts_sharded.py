import json, sys, time, os
from pathlib import Path
sys.path.insert(0, '/home/staff_xiaobo_jin/xbjin_data/T2P-Agent')
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from t2p.student import DEFAULT_MODEL_PATH, render_prompt, _parse_first_json, validate_output

base=Path('/data/modelscope_staff_xiaobo_jin/T2P-Agent/pilots')
shard=int(os.environ['T2P_SHARD'])
out=base/('opd_real_rollouts_shard%d.jsonl' % shard)
err=base/('opd_real_rollouts_shard%d.errors.jsonl' % shard)
done=set()
for p in (base/'opd_real_rollouts.jsonl', base/'opd_real_rollouts.errors.jsonl', out, err):
    if p.exists():
        with p.open() as f:
            for line in f:
                if line.strip(): done.add(json.loads(line)['case_id'])
processor=AutoProcessor.from_pretrained(DEFAULT_MODEL_PATH,local_files_only=True)
quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16)
model=AutoModelForImageTextToText.from_pretrained(DEFAULT_MODEL_PATH,local_files_only=True,device_map={'':0},quantization_config=quant)
model=PeftModel.from_pretrained(model,str(base/'student_qwen35_sft_2000')).eval()
print('model_ready resumed',len(done),flush=True)
with (base/'pilot2000_replay.jsonl').open() as source, out.open('a') as good, err.open('a') as bad:
    for idx, line in enumerate(source):
        if not line.strip(): continue
        if idx % 2 != shard: continue
        case=json.loads(line); cid=case['case_id']
        if cid in done: continue
        started=time.time()
        try:
            obj=case['objective_state']
            tokens=processor.tokenizer(render_prompt(obj),return_tensors='pt').to(model.device)
            with torch.inference_mode():
                seq=model.generate(**tokens,max_new_tokens=384,do_sample=False)
            text=processor.tokenizer.decode(seq[0][tokens['input_ids'].shape[1]:],skip_special_tokens=True)
            result=_parse_first_json(text)
            if not validate_output(result,obj): raise ValueError('invalid student output')
            good.write(json.dumps({'case_id':cid,'objective_state':obj,'student_output':result},ensure_ascii=False)+'\n'); good.flush()
            status='ok'
        except Exception as exc:
            bad.write(json.dumps({'case_id':cid,'error':str(exc)[:500]},ensure_ascii=False)+'\n'); bad.flush(); status='failed'
        done.add(cid)
        print('processed',len(done),'of 2000',status,'case',cid,'seconds',round(time.time()-started,1),flush=True)
