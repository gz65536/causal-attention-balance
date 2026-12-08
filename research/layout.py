"""Static token ownership for a Cartesian Q x K x head-lane grid.

All arrays use zero-based global positions or physical ranks. A cell is a
(q, k) pair. A head lane is a member of that cell's process group.
"""
from collections import defaultdict
from dataclasses import dataclass
import math
import numpy as np


def rank_order(shape, fold=False):
    """Return the physical rank for each logical rank (q, k, lane).

    The folded order maximizes the number of external reversal pairs sharing
    a cell. This permits long physical paths; it is not a topology heuristic.
    """
    cells, lanes = math.prod(shape[:2]), shape[2]
    n = cells * lanes
    if not fold:
        return np.arange(n)
    if n % 2:
        raise ValueError("This folded construction assumes an even rank count")
    groups = [[] for _ in range(cells)]
    left = 0
    for group in groups:
        for _ in range(lanes//2):
            group.extend([left, n-1-left])
            left += 1
    if lanes % 2:
        for a in range(0,cells,2):
            groups[a].append(left)
            groups[a+1].append(n-1-left)
            left += 1
    return np.asarray([r for group in groups for r in sorted(group)])


def mirror_repair(owner, cell):
    """Minimum row relocation to make cell labels reversal invariant.

    Incoming rows are sent directly to vacancies in their chosen cell.
    Even cell capacities suffice, including when individual ranks are odd.
    """
    owner = np.asarray(owner,dtype=int)
    cell = np.asarray(cell,dtype=int)
    if owner.size % 2:
        raise ValueError("An even number of units is required")
    cell_sizes = np.bincount(cell[owner],minlength=max(cell)+1)
    if np.any(cell_sizes % 2):
        raise ValueError("A reflected cell requires an even capacity")
    pair_groups = defaultdict(list)
    for i in range(owner.size//2):
        j = owner.size-1-i
        a,b = owner[i],owner[j]
        if cell[a]==cell[b]:
            continue
        if a>b:
            a,b,i,j=b,a,j,i
        pair_groups[a,b].append((i,j))

    moves = []  # (original position, destination cell)
    residual = []
    for (a,b),edges in pair_groups.items():
        half = len(edges)//2
        moves.extend((j,cell[a]) for i,j in edges[:half])
        moves.extend((i,cell[b]) for i,j in edges[half:2*half])
        if len(edges)%2:
            i,j=edges[-1]
            residual.append((cell[a],cell[b],i,j))

    # At each cell the remaining edge degree is even. Orient closed trails.
    neighbors=defaultdict(list)
    for e,(u,v,_,_) in enumerate(residual):
        neighbors[u].append(e)
        neighbors[v].append(e)
    used=set()
    for start in list(neighbors):
        current=start
        while neighbors[current]:
            e=neighbors[current].pop()
            if e in used:
                continue
            used.add(e)
            u,v,i,j=residual[e]
            if u==current:
                moves.append((i,v))
                current=v
            else:
                moves.append((j,u))
                current=u
        if current!=start:
            raise AssertionError("Residual edges failed to form closed trails")
    assert len(used)==len(residual)
    vacancies=defaultdict(list)
    incoming=defaultdict(list)
    for token,destination in moves:
        rank=owner[token]
        vacancies[cell[rank]].append(rank)
        incoming[destination].append(token)
    repaired=owner.copy()
    for dest,indices in incoming.items():
        ranks=vacancies[dest]
        assert len(indices)==len(ranks)
        repaired[np.sort(indices)]=np.sort(ranks)
    assert np.array_equal(np.bincount(repaired,minlength=len(cell)),np.bincount(owner,minlength=len(cell)))
    assert np.array_equal(cell[repaired],cell[repaired][::-1])
    return repaired


@dataclass
class Plan:
    shape: tuple
    place: np.ndarray
    owner: np.ndarray
    qi: np.ndarray
    kj: np.ndarray
    kv_transpose: bool = False


def make_plan(length, shape, mode, tile=1, place=None):
    q,k,h=shape
    p=q*k*h
    if length%p or length%(p*tile):
        raise ValueError("Equal input chunks and whole ownership tiles are required")
    if place is None:
        place=rank_order(shape,mode=="folded")
    place=np.array(place,dtype=int)
    assert np.array_equal(np.sort(place),np.arange(p))
    cell=np.argsort(place)//h
    unit=np.arange(length//tile)
    base=unit//(len(unit)//p)
    if mode in ("folded","repaired"):
        owned=mirror_repair(base,cell)
    elif mode=="rank_mirror":
        owned=mirror_repair(base,np.arange(p))
    elif mode=="native":
        owned=base
    elif mode in ("cyclic","cyclic_joint"):
        if q!=k or tile!=1:
            raise ValueError("The Attention2D cyclic transpose control needs q=k and unit-stride tokens")
        # q is the fast residue; then the k-coordinate, then the head lane.
        owned=place[((unit%q)*k+(unit//q)%k)*h+(unit//(q*k))%h]
    else:
        raise ValueError(mode)
    owner=np.repeat(owned,tile)
    qi=cell[owner]//k
    kj=qi.copy() if mode=="cyclic" else cell[owner]%k
    return Plan(shape,place,owner,qi,kj,mode=="cyclic")


def valid_pairs(qi,kj,q,k):
    """Inclusive causal pairs per cell, O(kL) memory accesses."""
    counts=np.zeros((q,k),dtype=np.int64)
    for j in range(k):
        np.add.at(counts[:,j],qi,np.cumsum(kj==j,dtype=np.int64))
    return counts


def nsplit(owner,cells):
    half=len(owner)//2
    return int(np.count_nonzero(cells[owner[:half]] != cells[owner[::-1][:half]]))

