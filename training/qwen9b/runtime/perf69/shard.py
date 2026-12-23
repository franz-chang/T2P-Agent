"""Reschedule a single existing batch, never move examples between updates."""
import hashlib
def key(batch):
    return hashlib.sha256(repr(list(batch)).encode()).hexdigest()

def balance(lengths):
    assert len(lengths)%2==0
    # Assign long examples first, respecting the exact per-GPU sample count.
    ids=sorted(range(len(lengths)), key=lambda i:-lengths[i])
    shards=[[],[]]
    work=[0,0]
    for j in ids:
        r=min((k for k in (0,1) if len(shards[k])<len(ids)//2),key=lambda k:work[k])
        work[r]+=lengths[j]
        shards[r].append(j)
    # Improve the residual load by exchanging pairs while it strictly helps.
    def gap(i,j):
        return abs(work[0]-work[1]-2*(lengths[i]-lengths[j]))
    while True:
        diff=abs(work[0]-work[1])
        best,i,j=min((gap(i,j),i,j) for i in shards[0] for j in shards[1])
        if best>=diff:break
        work[0]+=lengths[j]-lengths[i]
        work[1]+=lengths[i]-lengths[j]
        shards[0].remove(i); shards[0].append(j)
        shards[1].remove(j); shards[1].append(i)
    # Keep the original rank layout on a tie.
    if abs(sum(lengths[::2])-sum(lengths[1::2]))<=abs(work[0]-work[1]):
        return [list(range(k,len(lengths),2)) for k in (0,1)]
    return [sorted(s) for s in shards]

def check(batch,shards):
    assert len(shards)==2 and len(shards[0])==len(shards[1])
    assert sorted(shards[0]+shards[1])==list(range(len(batch)))
