"""Rank placement, token ownership, collective schedules, and routed byte accounting."""
import itertools
import math
from functools import lru_cache
import numpy as np


def groups(length, count, striped):
    token = np.arange(length)
    if striped:
        return token % count, token // count
    return token // (length // count), token % (length // count)


def ownership(length, layout, order):
    q, k, h = layout
    qi, offset = groups(length, q, order == "striped")
    kj, koff = groups(length, k, order == "striped")
    rows = length // q
    owner = qi*k*h + offset // (rows // (k*h))
    qseed = qi*k*h + (offset // (rows // k))*h
    kvseed = (koff // (length // (k*q)))*k*h + kj*h
    return qi, kj, owner, qseed, kvseed


def causal_counts(qi, kj, q, k):
    # Inclusive prefix count of keys in each partition, summed by query partition.
    return np.stack([np.bincount(qi, weights=np.cumsum(kj == j), minlength=q)
                     for j in range(k)], axis=1).astype(np.int64)


def traffic(source, target, size, n=64):
    return np.bincount(source*n+target, minlength=n*n).reshape(n,n)*size


def placements(layout):
    ranks = np.arange(64)
    axes = np.array(np.unravel_index(ranks, layout))
    widths = [n.bit_length()-1 for n in layout]
    found = set()
    for perm in itertools.permutations(range(3)):
        bits = [[(axes[a] >> b) & 1 for b in reversed(range(widths[a]))] for a in perm]
        for kind in ("pack","weave"):
            seq = (sum(bits, []) if kind == "pack" else
                   [row[i] for i in range(max(widths)) for row in bits if i < len(row)])
            placement = sum(v << (5-j) for j,v in enumerate(seq))
            key = tuple(placement)
            if key not in found:
                found.add(key)
                yield kind+"".join(map(str,perm)), placement


class Mesh:
    def __init__(self, shape):
        self.shape = shape
        coord = np.array(list(np.ndindex(shape)))
        src, dst = np.indices((64,64)).reshape(2,-1)
        cur = coord[src].copy()
        end = coord[dst]
        self.hops = abs(cur-end).sum(axis=1)
        edges, pairs, axes = [], [], []
        # Precompute deterministic XYZ paths from every physical rank to every other rank.
        for axis, extent in enumerate(shape):
            for _ in range(extent-1):
                idx = np.flatnonzero(cur[:,axis] != end[:,axis])
                sign = np.sign(end[idx,axis]-cur[idx,axis])
                start = np.ravel_multi_index(cur[idx].T, shape)
                eid = (axis*2+(sign > 0))*64 + start
                edges.extend(eid)
                pairs.extend(idx)
                cur[idx,axis] += sign
        self.edge = np.array(edges)
        self.pair = np.array(pairs)
        self.dims = len(shape)

    def metrics(self, physical):
        t = physical.copy()
        np.fill_diagonal(t, 0)
        flat = t.ravel()
        load = np.bincount(self.edge, weights=flat[self.pair], minlength=self.dims*128)
        peaks = load.reshape(self.dims,-1).max(axis=1)
        endpoint = max(t.sum(axis=0).max(), t.sum(axis=1).max())
        return self.hops[flat>0].max(initial=0), peaks, endpoint


def collective(layout, axis, full_bytes, scatter, algorithm="recursive"):
    n = math.prod(layout)
    span = layout[axis]
    stride = math.prod(layout[axis+1:])
    ranks = np.arange(n)
    if algorithm=="ring":
        pos=(ranks//stride)%span
        partner=ranks+(((pos+1)%span)-pos)*stride
        out=np.zeros((n,n))
        out[ranks,partner]=full_bytes/span
        for _ in range(span-1):
            yield out
        return
    for depth in range(span.bit_length()-1):
        # Halve largest address bit first for reduce-scatter; reverse for all-gather.
        bit = span.bit_length()-2-depth if scatter else depth
        partner = ranks ^ ((1 << bit)*stride)
        size = full_bytes/(2**(depth+1)) if scatter else full_bytes*(2**depth)/span
        out = np.zeros((n,n))
        out[ranks,partner] = size
        yield out


def physical_matrix(mat, place):
    inv = np.argsort(place)
    return mat[np.ix_(inv,inv)]


def core_events(cfg, length, batch, layout, order, consumer, policy, algorithm="recursive", prepared=None):
    """All internal ranks indexed in lexicographic (q,k,h) order. No external movement here."""
    q,k,h = layout
    d,H,F = cfg["width"],cfg["heads"],cfg["ff_multiplier"]*cfg["width"]
    b,a = cfg["bytes"],cfg["accumulator_bytes"]
    qi,kj,owner,qs,ks = ownership(length,layout,order) if prepared is None else prepared
    src = batch*length//64
    rows, keys = batch*length//q, batch*length//k
    slab = rows//k
    tokens = src*d*b
    visible = causal_counts(qi,kj,q,k)
    assert visible.sum() == length*(length+1)//2
    headwidth = d//h
    qr, kr = rows*headwidth*b, 2*keys*headwidth*b
    state = rows*(headwidth+2*H//h)*a
    partial = slab*d*a
    rep = consumer=="tensor" and policy=="replicate"
    normbytes = tokens*(h if rep else 1)
    weights = cfg["blocks"]*b*(3*d*d+d*d//h+2*d*F//(h if consumer=="tensor" else 1))
    if policy=="transpose":
        weights += cfg["blocks"]*b*(d*d-d*d//h)
    # Peak of declared conservative rank buffers. Reusable communication workspace below.
    memory = weights
    local_us, net = {}, []
    def op(label, flops, moved):
        local_us[label] = local_us.get(label,0)+max(
            flops/(cfg["rate_TF"]*1e6), moved/(cfg["hbm_TB"]*1e6))
    def communication(label, mats):
        for m in mats:
            net.append((label,m))
    def coll(axis, full_bytes, scatter):
        return collective(layout,axis,full_bytes,scatter,algorithm)
    def reserve(*buffers):
        nonlocal memory
        memory=max(memory, weights+sum(buffers))
    pack = np.zeros((64,64))
    for head in range(h):
        pack += traffic(owner, qs+head, batch*b*headwidth)
        pack += traffic(owner, ks+head, batch*b*headwidth*2)
    if rep:
        communication("entry_replication",coll(2,slab*d*b,False))
    for layer in range(cfg["blocks"]):
        op("norm_residual",8*src*d,2*tokens)
        op("qkv_projection",6*src*d*d,3*d*d*b+4*tokens)
        if np.any(pack-np.diag(pack.diagonal())):
            op("pack_unpack",0,12*tokens)
        communication("qkv_exchange",[pack])
        communication("q_broadcast",coll(1,qr,False))
        communication("kv_broadcast",coll(0,kr,False))
        op("attention",batch*visible.max()*(4*headwidth+5*H//h),qr+kr+state)
        communication("state_merge",coll(1,state,True))
        # Eight scalar-equivalent operations per vector lane per merge; rows halve each step.
        op("state_arithmetic",8*rows*headwidth*(1-1/k),3*state*(1-1/k))
        if policy=="transpose":
            if h>1:
                ranks=np.arange(64)
                exchange=np.zeros((64,64))
                for lane in range(h):
                    exchange[ranks,(ranks//h)*h+lane]=src*headwidth*b
                communication("head_transpose",[exchange])
                op("head_pack_unpack",0,4*tokens)
            op("output_projection",2*src*d*d,2*tokens+d*d*b)
        else:
            op("output_projection",2*slab*headwidth*d,slab*headwidth*b+headwidth*d*b+partial)
            communication("wo_scatter",coll(2,partial,True))
            op("wo_sum",slab*d*(1-1/h),3*partial*(1-1/h))
            op("wo_cast",src*d,src*d*(a+b))
        if policy=="replicate":
            # Both policies cast the completed reduce-scatter result before any optional gather.
            communication("wo_gather",coll(2,slab*d*b,False))
        active = src*h if rep else src
        op("norm_residual",10*active*d,5*normbytes)
        if consumer=="tensor" and not rep:
            communication("ff_input",coll(2,slab*d*b,False))
        inner = F//h if consumer=="tensor" else F
        nrows = slab if consumer=="tensor" else src
        inter=nrows*inner*b
        op("ff_up",2*nrows*d*inner,d*inner*b+nrows*d*b+inter)
        op("relu",nrows*inner,2*inter)
        outbytes=nrows*d*(a if consumer=="tensor" else b)
        op("ff_down",2*nrows*d*inner,inner*d*b+inter+outbytes)
        if consumer=="tensor":
            communication("ff_scatter",coll(2,slab*d*a,True))
            op("ff_sum",slab*d*(1-1/h),3*slab*d*a*(1-1/h))
            op("ff_cast",src*d,src*d*(a+b))
            if rep and layer+1<cfg["blocks"]:
                communication("ff_gather",coll(2,slab*d*b,False))
        finalrows=src if layer+1==cfg["blocks"] else active
        op("norm_residual",finalrows*d,3*finalrows*d*b)
        # Named high-water buffers permit streaming; reserve up to two full communication
        # work buffers at each stage, also for homogeneous ranks at topology boundaries.
        reserve(normbytes,4*tokens,6*tokens)
        reserve(normbytes,qr,kr,3*state,64*64*a)
        if policy=="transpose":
            reserve(normbytes,4*tokens,src*d*a)
        else:
            reserve(normbytes,slab*headwidth*b,3*partial)
        reserve(2*normbytes,3*slab*d*b if consumer=="tensor" else tokens,inter,3*outbytes)
    return owner, net, local_us, memory, int(visible.max()), int((visible==0).sum()*h)


def boundary(length,batch,owner,place,b):
    natural = np.arange(length)//(length//64)
    mat=traffic(natural,place[owner],batch*b)
    return mat,mat.T

