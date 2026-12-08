"""Independent small exhaustive tests, attained witnesses and counterexamples."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import csv
import json
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from layout import make_plan, mirror_repair, nsplit, rank_order, valid_pairs

OUT=Path(__file__).resolve().parent/"data"


def words(counts,prefix=()):
    if not any(counts):
        yield prefix
        return
    for sym,n in enumerate(counts):
        if n:
            counts[sym]-=1
            yield from words(counts,prefix+(sym,))
            counts[sym]+=1


def brute_work(word,q,k,chunk):
    label=np.repeat(np.array(word),chunk)
    query,key=np.tril_indices(len(label))
    return np.bincount((label[query]//k)*k+label[key]%k,minlength=q*k).reshape(q,k)


def enumeration():
    rows=[]
    for q,k,h in [(2,2,1),(2,3,1),(2,4,1),(1,2,3),(2,1,3),(2,2,2),(1,2,4),(2,1,2)]:
        counts=[h]*(q*k)
        balanced=0
        n=0
        best=None
        witness=None
        for word in words(counts):
            w=brute_work(word,q,k,2)
            balanced+=int(w.max()==w.min())
            n+=1
            if best is None or w.max()<best:
                best=int(w.max())
                witness=list(word)
        assert n==math.factorial(q*k*h)//(math.factorial(h)**(q*k))
        assert (balanced>0)==(h%2==0)
        mean=(2*q*k*h)*(2*q*k*h+1)/(2*q*k)
        assert h%2==0 or best-mean>=2
        rows.append(dict(q=q,k=k,h=h,chunk=2,distinct=n,balanced=balanced,min_peak=best,
                         mean=mean,witness=witness))
    return rows


def assignment_oracle(owner,cell):
    # Assign pairs to cell slots; the cost counts endpoints outside the chosen cell.
    a=cell[owner[:len(owner)//2]]
    b=cell[owner[::-1][:len(owner)//2]]
    sizes=np.bincount(cell[owner])
    assert np.all(sizes%2==0)
    slots=np.repeat(np.arange(len(sizes)),sizes//2)
    cost=(a[:,None]!=slots[None,:]).astype(int)+(b[:,None]!=slots[None,:]).astype(int)
    i,j=linear_sum_assignment(cost)
    return int(cost[i,j].sum())


def run():
    OUT.mkdir(exist_ok=True)
    exhaustive=enumeration()
    rng=np.random.default_rng(1301)
    oracle=[]
    for q,k,h,chunk in [(2,2,2,3),(2,3,1,4),(2,3,3,4),(3,2,2,5),(3,2,4,1),
                         (1,4,2,7),(2,4,1,2),(3,4,2,2)]:
        p=q*k*h
        for i in range(16):
            group=rng.permutation(np.repeat(np.arange(q*k),h))
            orig=np.repeat(np.arange(p),chunk)
            if i%2:
                rng.shuffle(orig)
            dest=mirror_repair(orig,group)
            optimum=assignment_oracle(orig,group)
            observed=int(np.sum(orig!=dest))
            assert observed==optimum==nsplit(orig,group)
            assert np.array_equal(np.bincount(orig),np.bincount(dest))
            assert np.array_equal(group[dest],group[dest][::-1])
            w=valid_pairs(group[dest]//k,group[dest]%k,q,k)
            assert w.max()==w.min()
            oracle.append(dict(q=q,k=k,h=h,chunk=chunk,trial=i,shuffled=bool(i%2),
                               splits=nsplit(orig,group),oracle=optimum,moved=observed))
    variable=[]
    for trial in range(48):
        cell=rng.permutation(np.repeat(np.arange(4),3))
        capacities=np.zeros(12,int)
        for c in range(4):
            slots=np.flatnonzero(cell==c)
            size=2*int(rng.integers(1,10))
            capacities[slots]=rng.multinomial(size,[.15,.35,.50])
        orig=np.repeat(np.arange(12),capacities)
        rng.shuffle(orig)
        dest=mirror_repair(orig,cell)
        cost=assignment_oracle(orig,cell)
        assert cost==np.count_nonzero(orig!=dest)==nsplit(orig,cell)
        assert np.array_equal(np.bincount(dest,minlength=12),capacities)
        assert np.array_equal(cell[dest],cell[dest][::-1])
        variable.append(dict(trial=trial,capacities=capacities.tolist(),cells=cell.tolist(),optimum=cost))
    construction=[]
    for q,k,h in [(2,2,2),(2,3,2),(3,2,4),(4,4,4),(2,3,3),(4,2,1),(1,2,5)]:
        p=q*k*h
        n=32*p
        for mode in ("native","repaired","rank_mirror","folded"):
            plan=make_plan(n,(q,k,h),mode)
            w=valid_pairs(plan.qi,plan.kj,q,k)
            wslow=brute_work(plan.qi*k+plan.kj,q,k,1)
            assert np.array_equal(w,wslow)
            moved=int(sum(plan.owner!=np.arange(n)//32))
            if mode=="folded":
                assert w.max()==w.min()
                assert moved==(n//(2*h) if h%2 else 0)
            # Aligned tiles: count complete causal tile pairs and diagonal tiles separately.
            b=4
            assert np.all(plan.qi.reshape(-1,b)==plan.qi[::b,None])
            assert np.all(plan.kj.reshape(-1,b)==plan.kj[::b,None])
            tw=valid_pairs(plan.qi[::b],plan.kj[::b],q,k)
            diag=np.bincount((plan.qi*k+plan.kj)[::b],minlength=q*k).reshape(q,k)
            if mode!="native":
                assert np.ptp(tw)==np.ptp(diag)==0
            construction.append(dict(q=q,k=k,h=h,length=n,mode=mode,moved=moved,peak=int(w.max()),
                min=int(w.min()),tile=b,full_tiles=(tw-diag).tolist(),diag_tiles=diag.tolist()))
    # Deliberately break the single-document mask with an off-center packed boundary.
    example=make_plan(32,(2,2,2),"folded")
    docs=np.arange(32)>=9
    qi,ki=np.tril_indices(32)
    ok=docs[qi]==docs[ki]
    packed=np.bincount(example.qi[qi[ok]]*2+example.kj[ki[ok]],minlength=4).reshape(2,2)
    assert np.ptp(packed)>0
    # Mirror-invariance is sufficient, not necessary for an individual word.
    nonsymmetric=next(w for w in words([2]*4) if w!=w[::-1] and np.ptp(brute_work(w,2,2,2))==0)
    # Sharp additive cost of insisting on reflection when any balanced word is acceptable.
    sharp=[0,3,1,2,3,0,2,1]
    excess=[]
    for chunk in (1,2,7,32):
        orig=np.repeat(np.arange(8),chunk)
        cell=np.array(sharp)
        assert np.all(brute_work(sharp,2,2,chunk)==8*chunk**2+chunk)
        dest=mirror_repair(orig,cell)
        folded=int(np.count_nonzero(orig!=dest))
        assert folded==assignment_oracle(orig,cell)==len(orig)//2
        excess.append(dict(chunk=chunk,length=len(orig),native_moves=0,mirror_minimum=folded))
    try:
        mirror_repair(np.arange(4),np.arange(4))
    except ValueError:
        pass
    else:
        raise AssertionError("Odd cell capacities must reject pair-only repair")
    result=dict(enumeration=exhaustive,assignment_oracle=oracle,heterogeneous_oracle=variable,construction=construction,
                packed_boundary=9,packed_counts=packed.tolist(),nonmirror_balanced_word=nonsymmetric,
                maximal_excess_word=sharp,maximal_excess=excess)
    (OUT/"proof_checks.json").write_text(json.dumps(result,indent=1),encoding="utf8")
    print("Checked",sum(r["distinct"] for r in exhaustive),"ownership words and",
          len(oracle)+len(variable),"assignment optima; packed counts",packed.tolist(),flush=True)

if __name__=="__main__":
    run()

