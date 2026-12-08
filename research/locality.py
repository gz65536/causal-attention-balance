"""Certified boundary-movement versus head-group diameter on two non-wrapping meshes."""
from pathlib import Path
import json
import itertools
import sys
import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

OUT=Path(__file__).resolve().parent/"data"

def group_matching(dist,groups,limit,n,seed):
    """Pair groups within the diameter limit, prioritizing internal reversal pairs."""
    graph=nx.Graph()
    graph.add_nodes_from(range(len(groups)))
    rng=np.random.default_rng(seed)
    for i,g in enumerate(groups):
        for j in range(i):
            other=groups[j]
            diameter=max(dist[a,b] for a in g for b in other)
            if diameter>limit:
                continue
            mirrored=sum(n-1-a in other for a in g)
            # Integral primary weight dominates all secondary scores of an entire matching.
            tie=int(rng.integers(100)) if seed else 0
            graph.add_edge(i,j,weight=int(mirrored*10_000_000-100*diameter+tie))
    edges=nx.max_weight_matching(graph,maxcardinality=True)
    if len(edges)*2!=len(groups):
        return None
    return sorted(tuple(sorted(groups[a]+groups[b])) for a,b in edges)


def score(dist,groups,n,h):
    assert sorted(x for g in groups for x in g)==list(range(n))
    assert all(len(g)==h for g in groups)
    diameter=max(dist[a,b] for g in groups for a in g for b in g)
    moved_pairs=n//2-sum(sum(n-1-a in g for a in g)//2 for g in groups)
    return int(diameter),int(moved_pairs)


def small_exact_cover(dist,limit,n,h):
    # Enumerate all small diameter-feasible cells and try to attain the distance certificate.
    # A solver status by itself is never used to upgrade a witness to an exact result.
    options=[]
    for a in range(n):
        near=np.flatnonzero((dist[a]<=limit)&(np.arange(n)>a))
        for rest in itertools.combinations(near,h-1):
            group=(a,)+rest
            if all(dist[x,y]<=limit for x,y in itertools.combinations(rest,2)):
                options.append(group)
    obj=[-sum(n-1-a in g for a in g)//2 for g in options]
    cover=np.zeros((n,len(options)),int)
    for j,g in enumerate(options):
        cover[list(g),j]=1
    fit=milp(obj,integrality=np.ones(len(obj)),bounds=Bounds(0,1),
        constraints=LinearConstraint(csc_matrix(cover),1.,1.),options={'time_limit':2.})
    if fit.x is not None:
        answer=[g for g,x in zip(options,fit.x) if x>.5]
        score(dist,answer,n,h)
        return answer
    return None


def run():
    OUT.mkdir(exist_ok=True)
    rows=[]
    for shape in ((8,8),(4,4,4)):
        loc=np.array(list(np.ndindex(shape)))
        n=len(loc)
        dist=np.abs(loc[:,None,:]-loc[None,:,:]).sum(-1)
        for h in (2,4):
            previous=None
            for limit in range(1,int(dist.max())+1):
                if limit==1 and h==4: # a grid is bipartite: no 4-clique of diameter 1
                    rows.append(dict(mesh=shape,h=h,limit=limit,status="infeasible",groups=[]))
                    continue
                lower=int(np.sum(np.diag(dist[:,::-1])>limit)//2)
                candidates=[]
                if previous is not None:
                    candidates.append(previous)
                for seed in range(10):
                    g=group_matching(dist,[(p,) for p in range(n)],limit,n,seed)
                    if g is not None and h==4:
                        g=group_matching(dist,g,limit,n,seed)
                    if g is not None:
                        candidates.append(g)
                        if score(dist,g,n,h)[1]==lower:
                            break
                if not candidates:
                    # Always available on these grids for D>=2: adjacent 2x2 blocks.
                    indices=np.arange(n).reshape(shape)
                    if h==4:
                        g=[tuple(indices[tuple(prefix)+(slice(i,i+2),slice(j,j+2))].ravel())
                           for prefix in np.ndindex(shape[:-2]) for i in range(0,shape[-2],2)
                           for j in range(0,shape[-1],2)]
                    else:
                        g=[(r,r+1) for r in range(0,n,2)]
                    candidates.append(g)
                diameter,moved,g=min(
                        ((score(dist,c,n,h)[0],score(dist,c,n,h)[1],c) for c in candidates),
                        key=lambda v:(v[1],v[0]))
                assert diameter<=limit and moved>=lower
                if shape==(8,8) and h==4 and limit==2 and moved>lower:
                    certificate=OUT.parent/'certificates'/'plane_h4_D2.json'
                    witness=small_exact_cover(dist,limit,n,h) if '--rediscover' in sys.argv else json.loads(certificate.read_text())
                    if witness is not None and score(dist,witness,n,h)[1]<moved:
                        g=witness
                        diameter,moved=score(dist,g,n,h)
                assert diameter<=limit and moved>=lower
                # For h=2 the first matching is an exact cardinality/primary-weight optimum.
                status="exact" if h==2 or moved==lower else "bounds"
                previous=g
                rows.append(dict(mesh=shape,h=h,limit=limit,diameter=diameter,status=status,
                    distance_lower_pairs=lower,witness_split_pairs=moved,moved_fraction=moved/n,
                    groups=[list(map(int,c)) for c in g]))
    (OUT/"locality.json").write_text(json.dumps(rows,indent=1),encoding="utf8")
    print("Locality cases",len(rows),{k:sum(r["status"]==k for r in rows)
          for k in ("exact","bounds","infeasible")},flush=True)

if __name__=="__main__":
    run()

