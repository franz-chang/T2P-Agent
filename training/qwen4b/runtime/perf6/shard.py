"""Partition existing batches by length only, with equal cardinalities."""
import hashlib

def key(batch):
    return hashlib.sha256(repr(list(batch)).encode()).hexdigest()

def stock(n):
    return [list(range(k,n,6)) for k in range(6)]

def check(batch,shards):
    assert len(shards)==6 and all(len(s)*6==len(batch) for s in shards)
    assert sorted(sum(shards,[]))==list(range(len(batch)))

def balance(lengths):
    n=len(lengths)
    assert n and n%6==0
    shards=[[] for _ in range(6)]
    work=[0]*6
    for j in sorted(range(n),key=lambda j:-lengths[j]):
        k=min((i for i in range(6) if len(shards[i])<n//6),key=lambda i:work[i])
        shards[k].append(j)
        work[k]+=lengths[j]
    def exchanges():
        for a in range(6):
            for b in range(a):
                for i in shards[a]:
                    for j in shards[b]:
                        d=lengths[i]-lengths[j]
                        yield d*(work[a]-work[b]-d),a,b,i,j,d
    while True:
        gain,a,b,i,j,d=max(exchanges())
        if gain<=0: break
        shards[a].remove(i); shards[b].remove(j)
        shards[a].append(j); shards[b].append(i)
        work[a]-=d; work[b]+=d
    if max(work)>=max(sum(lengths[i::6]) for i in range(6)):
        return stock(n)
    return [sorted(shards[i]) for i in sorted(range(6),key=lambda i:work[i])]
