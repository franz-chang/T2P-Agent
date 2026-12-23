import os,json,hashlib,time
from pathlib import Path
from collections import Counter
from scripts.run import examples,ReplayMemory,read_json,read_rows
class CachedMemory:
    mode='dual-v1'
    def __init__(self,w):
        self.rows={a:(u,v) for a,u,v in read_rows(w/'sft_windows.jsonl')}
    def search(self,obj,state,k,exclude=None,exclude_user=None):
        assert k==5 and exclude_user==self.rows[exclude][0]
        return self.rows[exclude][1]

if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    w=Path(__file__).resolve().parents[1]
    rows=list(read_rows(w/'replay/replay.jsonl'))
    users=read_json(w/'runtime/artifacts/stage1_glm/data/replay_sequences.json')
    refs=list(read_rows(w/'replay/reflections.jsonl'))
    memory=ReplayMemory(rows,users,mode='dual-v1')
    assert len(memory.action_memory.click.entries)==7521 and len(memory.action_memory.navigation.entries)==6888
    byid={r['case_id']:r for r in rows}
    assert len(byid)==len(rows)==39153
    n=Counter()
    alloc=Counter()
    tmp=w/'windows.pending'
    with tmp.open('w') as f:
        for row in examples(rows,refs,memory,5):
            kind=row['mode']
            n[kind]+=1
            if kind!='action':continue
            a=row['source']['case_id']
            u=byid[a]['user']
            v=row['context']['retrieved']
            nav=sum(x['memory_role']=='navigation' for x in v)
            assert len(v)<=5 and nav<=1 and row['context']['memory_mode']=='dual-v1'
            for x in v:
                assert x['action'] and all(byid[t['case_id']]['user']!=u and 'behavior_label' not in t for t in x['trajectory_window'])
            alloc[f'{len(v)-nav}+{nav}']+=1
            f.write(json.dumps([a,u,v],ensure_ascii=False,separators=(',',':'))+'\n')
            if n[kind]%250==0:print(n[kind],14409,time.strftime('%T'),flush=True)
    assert n==dict(action=14409,state=39153,reflection=39),n
    tmp.replace(w/'sft_windows.jsonl')
    print(n,alloc,flush=True)
    (w/'prepared.json').write_text(json.dumps(dict(counts=n,allocation=alloc,memory_mode='dual-v1')))
