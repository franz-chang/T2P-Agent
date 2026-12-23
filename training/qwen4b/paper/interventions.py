from common import *
from copy import deepcopy
from t2p.protocol import valid_state,click_items
from t2p.policy import context_for
from t2p.retrieval import trim_windows

def donors(rows):
    groups=collections.defaultdict(list)
    items=read(F/'data/items.json')
    for j,(_,u,t,h,ids) in enumerate(rows):
        for k in range(3):
            groups[k,tuple(sorted(items[ids['bert4rec'][k*8]]['groups']))].append((j,u))
    pairs={}
    for key,allrows in sorted(groups.items()):
        k=key[0]
        random.Random(str((42,key))).shuffle(allrows)
        while allrows:
            j,u=allrows.pop()
            p=next((i for i,(_,v) in enumerate(allrows) if u!=v),None)
            if p is None:continue
            l,v=allrows.pop(p)
            pairs[j,k]=l;pairs[l,k]=j
    return pairs

def rebind(state,x):
    z=deepcopy(state)
    ev={}
    for prefix,cards in [('history_item_',x['history_context']),('page_card_',x['page_context']['visible_items'])]:
        for i,c in enumerate(cards):
            for g in c['groups']:ev[g]=prefix+str(i)
    gs=[g for g,_ in z['preference_profile']]+z['latent_intent']['target_groups']
    if not gs or any(g not in ev for g in gs):return None
    z['evidence_ids']=sorted(set(ev[g] for g in gs))
    return z if valid_state(z,x) else None

def perturb(p,mem,x,u,original,donor):
    ids=click_items(x)
    assert original['ids']==ids and original['version']==x['page_context']['page_version']
    result={'original':original['prob'],'ids':ids}
    old=original['states']
    frozen=[]
    for c in old:
        ctx=context_for(x,c['state'],mem,5,exclude_user=u)
        wins=trim_windows(ctx['retrieved'],len(c['windows']))
        assert [w['case_id'] for w in wins]==[w[-1] for w in c['windows']]
        frozen.append(wins)
    def score(name,obj,zs,how):
        prob=[0.]*8
        for i,c in enumerate(zs):
            if how=='refresh':
                ctx=context_for(obj,c['state'],mem,5,exclude_user=u)
            else:
                wins=[] if how=='off' else frozen[i]
                ctx=dict(objective=obj,state=c['state'],retrieved=wins,memory_mode='dual-v1')
            q=p.distributions(ctx)[1]
            if how=='fixed' and len(ctx['retrieved'])!=len(frozen[i]):return
            for a,b in enumerate(ids):prob[a]+=c['weight']*q[click_items(obj).index(b)]
        assert abs(sum(prob)-1)<1e-5
        result[name]=prob
    score('memory_off',x,old,'off')
    for name,order in [('swap',[1,0,2,3,4,5,6,7]),('rotate',[4,5,6,7,0,1,2,3])]:
        obj=deepcopy(x);pg=obj['page_context'];cs=pg['visible_items'];acts=pg['legal_actions']
        pg['visible_items']=[dict(cs[b],bbox_id=a,bbox_xyxy=cs[a]['bbox_xyxy']) for a,b in enumerate(order)]
        pg['legal_actions']=[dict(acts[b],bbox_id=a) for a,b in enumerate(order)]+acts[8:]
        pg.pop('page_version');pg['page_version']=hashlib.sha256(json.dumps(pg,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:16]
        zs=deepcopy(old)
        for c in zs:
            c['state']['evidence_ids']=['page_card_'+str(order.index(int(v[10:]))) if v.startswith('page_card_') else
                'page_version_'+pg['page_version'] if v.startswith('page_version_') else v for v in c['state'].get('evidence_ids',[])]
        score(name,obj,zs,'fixed')
    if donor is not None and not any(c.get('fallback') for c in old+donor['states']):
        # Keep recipient state weights and retrieval slots fixed across the two interventions.
        basis=sorted(donor['states'],key=lambda c:-c['weight'])
        zs=[dict(state=rebind(basis[i%len(basis)]['state'],x),weight=c['weight']) for i,c in enumerate(old)]
        if all(c['state'] for c in zs):
            score('state_fixed',x,zs,'fixed')
            if 'state_fixed' in result:score('state_refresh',x,zs,'refresh')
    return result

def summary_perturb(load,ys,rows,fixed,scores):
    stats=collections.defaultdict(list)
    for j,(_,u,t,h,ids) in enumerate(rows):
        target=ys[j];order=ids['bert4rec']
        if target not in order:continue
        k,i=divmod(order.index(target),8)
        v=load('intervene',j)[k];base=v['original']
        assert v['ids']==order[8*k:k*8+8]
        for name in ('swap','rotate','memory_off','state_fixed','state_refresh'):
            if name not in v:continue
            q=v[name]
            stats[name].append((u,scores(q,i),scores(base,i),sum(abs(x-y) for x,y in zip(q,base))/2,
                             q.index(max(q))!=base.index(max(base))))
    return {name:dict(perturbed=fixed([(u,v) for u,v,*_ in values]),matched_original=fixed([(u,b) for u,v,b,*_ in values]),
                      tv=statistics.mean(x[3] for x in values),flips=sum(x[4] for x in values),n=len(values))
            for name,values in stats.items()}
