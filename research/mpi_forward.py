"""Two full causal Transformer blocks. Run with an existing mpi4py and mpiexec."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import math
import os
import platform
import random
import sys

# One numerical thread per MPI process. Optional fixed affinity for a shared workstation.
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
if os.environ.get("C3_LOCAL_CPUS"):
    import psutil
    worker=psutil.Process()
    worker.cpu_affinity([int(x) for x in os.environ["C3_LOCAL_CPUS"].split(",")])
    if os.name=="nt":
        worker.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

import numpy as np
import mpi4py
from mpi4py import MPI
from layout import make_plan, valid_pairs

ROOT=Path(__file__).resolve().parent
W=MPI.COMM_WORLD
R=W.rank


def weights_and_input(length,d,seed,dtype):
    rng=np.random.default_rng(seed)
    def weight(n,m):
        return (rng.normal(size=(n,m))/math.sqrt(n)).astype(dtype)
    x=rng.normal(size=(length,d)).astype(dtype)
    return x,[(weight(d,3*d),weight(d,d),weight(d,4*d),weight(4*d,d)) for _ in range(2)]


def norm(x):
    y=x-x.mean(axis=1,keepdims=True)
    return y/np.sqrt((y*y).mean(axis=1,keepdims=True)+x.dtype.type(1e-5))


def dense(x,weights,heads):
    n,d=x.shape
    mask=np.triu(np.ones((n,n),bool),1)
    for qkv,wo,up,down in weights:
        q,k,v=(norm(x)@qkv).reshape(n,3,heads,d//heads).transpose(1,2,0,3)
        logits=q@k.swapaxes(1,2)/x.dtype.type(math.sqrt(d//heads))
        logits[:,mask]=-np.inf
        prob=np.exp(logits-logits.max(axis=2,keepdims=True))
        y=(prob/prob.sum(axis=2,keepdims=True))@v
        x=x+y.transpose(1,0,2).reshape(n,d)@wo
        x=x+np.maximum(norm(x)@up,0)@down
    return x


class Move:
    """A fixed external permutation; count only numeric data sent to a different rank."""
    def __init__(self,src,dst):
        self.local=bool(np.array_equal(src,dst))
        own=np.flatnonzero(src==R)
        dest=np.flatnonzero(dst==R)
        self.send=[np.flatnonzero(dst[own]==p) for p in range(W.size)]
        self.recv=[np.flatnonzero(src[dest]==p) for p in range(W.size)]
        self.rows=sum(len(x) for i,x in enumerate(self.send) if i!=R)
        self.n=len(dest)

    def __call__(self,x):
        if self.local:
            return x
        d=x.shape[1]
        send=[v if i!=R else v[:0] for i,v in enumerate(self.send)]
        recv=[v if i!=R else v[:0] for i,v in enumerate(self.recv)]
        si=np.concatenate(send)
        ri=np.concatenate(recv)
        counts=np.array([d*len(t) for t in send],dtype="i")
        rc=np.array([d*len(t) for t in recv],dtype="i")
        typ=MPI.FLOAT if x.dtype==np.float32 else MPI.DOUBLE
        packed=np.ascontiguousarray(x[si])
        incoming=np.empty((len(ri),d),x.dtype)
        W.Alltoallv([packed,counts,typ],[incoming,rc,typ])
        out=np.empty((self.n,d),x.dtype)
        out[self.recv[R]]=x[self.send[R]]
        out[ri]=incoming
        return out


def gather(group,x):
    if group.size==1:
        return x
    out=np.empty((group.size,*x.shape),x.dtype)
    group.Allgather(np.ascontiguousarray(x),out)
    return out.reshape(-1,*x.shape[1:])


class Grid:
    def __init__(self,length,shape,mode,tile=1):
        self.plan=p=make_plan(length,shape,mode,tile=tile)
        self.q,self.k,self.h=shape
        self.idx=np.argsort(p.place)[R]
        i,j,l=np.unravel_index(self.idx,shape)
        self.i,self.j,self.l=map(int,(i,j,l))
        self.head=W.Split(int(i*self.k+j),int(l))
        self.row=W.Split(int(i*self.h+l),int(j))
        self.col=W.Split(int(j*self.h+l),int(i))
        base=np.arange(length)//(length//W.size)
        self.enter,self.leave=Move(base,p.owner),Move(p.owner,base)
        self.boundary_rows=W.allreduce(self.enter.rows+self.leave.rows)
        assert self.boundary_rows==2*np.count_nonzero(base!=p.owner)
        table=p.place.reshape(shape)
        def tokens(a,b):
            return np.concatenate([np.flatnonzero(p.owner==r) for r in table[a,b,:]])
        qids=np.concatenate([tokens(i,b) for b in range(self.k)])
        kids=np.concatenate([tokens(j,a) if p.kv_transpose else tokens(a,j) for a in range(self.q)])
        assert np.all(p.qi[qids]==i) and np.all(p.kj[kids]==j)
        self.peer=int(table[j,i,l]) if p.kv_transpose else R
        self.mask=qids[:,None]>=kids[None,:]
        self.visible=int(self.mask.sum())
        counts=valid_pairs(p.qi,p.kj,self.q,self.k)
        assert self.visible==counts[i,j]
        self.visible_range=[int(counts.min()),int(counts.max())]
        self.full_rect=len(qids)*len(kids)
        if tile>1:
            self.qorder,self.korder=np.argsort(qids),np.argsort(kids)
            self.qrestore=np.argsort(self.qorder)
            qt,kt=qids[self.qorder],kids[self.korder]
            for ids in (qt,kt):
                tiles=ids.reshape(-1,tile)
                assert np.all(tiles[:,0]%tile==0) and np.all(np.diff(tiles,axis=1)==1)
            self.strips=[]
            for start in range(0,len(qt),tile):
                stop=start+tile
                until=int(np.searchsorted(kt,qt[stop-1],side='right'))
                diagonal=bool(until and kt[until-1]==qt[stop-1])
                if until:
                    self.strips.append((start,stop,until,diagonal))
            self.diag_mask=np.triu(np.ones((tile,tile),bool),1)
            self.executed=sum((stop-start)*until for start,stop,until,_ in self.strips)
            self.executed_range=[W.allreduce(self.executed,op=MPI.MIN),W.allreduce(self.executed,op=MPI.MAX)]

    def close(self):
        for group in (self.head,self.row,self.col):
            group.Free()

    def project(self,y,wo,policy):
        h=self.h
        rows,dh=y.shape
        r=rows//h
        if h==1:
            return y@wo
        if policy=="transpose":
            send=np.ascontiguousarray(y.reshape(h,r,dh))
            recv=np.empty_like(send)
            self.head.Alltoall(send,recv)
            x=np.ascontiguousarray(recv.transpose(1,0,2)).reshape(r,h*dh)
            return x@wo
        part=y@wo[self.l*dh:(self.l+1)*dh]
        own=np.empty((r,wo.shape[1]),y.dtype)
        self.head.Reduce_scatter_block(part,own,op=MPI.SUM)
        if policy=="replicate":
            allrows=gather(self.head,own)
            own=allrows[self.l*r:(self.l+1)*r]
        return own

    def partial_state(self,Q,K,V,scale_factor,kernel):
        if kernel=='dense':
            score=Q@K.swapaxes(1,2)/scale_factor
            score[:,~self.mask]=-np.inf
            peak=score.max(axis=2)
            globalpeak=np.empty_like(peak)
            self.row.Allreduce(peak,globalpeak,op=MPI.MAX)
            assert np.isfinite(globalpeak).all()
            exp=np.exp(score-globalpeak[:,:,None])
            return exp@V,exp.sum(axis=2)
        Q,K,V=Q[:,self.qorder],K[:,self.korder],V[:,self.korder]
        peak=np.full(Q.shape[:2],-np.inf,Q.dtype)
        blocks=[]
        for start,stop,until,diag in self.strips:
            score=Q[:,start:stop]@K[:,:until].swapaxes(1,2)/scale_factor
            if diag:
                score[:,:,-(stop-start):][:,self.diag_mask]=-np.inf
            peak[:,start:stop]=score.max(axis=2)
            blocks.append((start,stop,until,score))
        globalpeak=np.empty_like(peak)
        self.row.Allreduce(peak,globalpeak,op=MPI.MAX)
        assert np.isfinite(globalpeak).all()
        acc=np.zeros_like(Q)
        den=np.zeros(Q.shape[:2],Q.dtype)
        for start,stop,until,score in blocks:
            exp=np.exp(score-globalpeak[:,start:stop,None])
            acc[:,start:stop]=exp@V[:,:until]
            den[:,start:stop]=exp.sum(axis=2)
        return acc[:,self.qrestore],den[:,self.qrestore]

    def attention(self,local,heads,kernel):
        n,_,d=local.shape
        h=self.h
        dh=d//h
        laneheads=heads//h
        send=np.ascontiguousarray(local.reshape(n,3,h,dh).transpose(2,0,1,3))
        if h>1:
            recv=np.empty_like(send)
            self.head.Alltoall(send,recv)
        else:
            recv=send
        seeds=recv.reshape(h*n,3,dh)
        q=gather(self.row,np.ascontiguousarray(seeds[:,0,:]))
        seedkv=np.ascontiguousarray(seeds[:,1:,:])
        if self.peer!=R:
            other=np.empty_like(seedkv)
            W.Sendrecv(seedkv,self.peer,11,other,self.peer,11)
            seedkv=other
        kv=gather(self.col,seedkv)
        def head_view(x):
            return x.reshape(len(x),laneheads,dh//laneheads).transpose(1,0,2)
        Q,K,V=head_view(q),head_view(kv[:,0,:]),head_view(kv[:,1,:])
        acc,den=self.partial_state(Q,K,V,local.dtype.type(math.sqrt(d//heads)),kernel)
        state=np.ascontiguousarray(np.concatenate([acc,den[:,:,None]],axis=2).transpose(1,0,2))
        out=np.empty((state.shape[0]//self.k,*state.shape[1:]),state.dtype)
        self.row.Reduce_scatter_block(state,out,op=MPI.SUM)
        return np.ascontiguousarray(out[:,:,:-1]/out[:,:,-1:]).reshape(-1,dh)

    def forward(self,canonical,weights,heads,policy,kernel='dense'):
        x=self.enter(canonical)
        for qkv,wo,up,down in weights:
            local=(norm(x)@qkv).reshape(len(x),3,x.shape[1])
            x=x+self.project(self.attention(local,heads,kernel),wo,policy)
            x=x+np.maximum(norm(x)@up,0)@down
        return self.leave(x)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--length",type=int,default=128)
    ap.add_argument("--width",type=int,default=256)
    ap.add_argument("--heads",type=int,default=8)
    ap.add_argument("--rounds",type=int,default=7)
    ap.add_argument("--out",default="data")
    ap.add_argument("--tile",type=int,default=1,help="Compare dense and actual tile skipping when greater than one")
    a=ap.parse_args()
    q,k,h=2,2,W.size//4
    if W.size not in (4,8) or a.length%W.size or a.width%a.heads or a.heads%h:
        raise ValueError("Requires four or eight ranks, equal input chunks, divisible heads")
    modes=["native","cyclic","rank_mirror","repaired","folded"]
    policies=["shard","replicate","transpose"] if h>1 else ["shard"]
    kernels=['dense']
    if a.tile>1:
        modes.remove('cyclic')
        policies=['transpose']
        kernels=['dense','skip']
    grids={mode:Grid(a.length,(q,k,h),mode,a.tile) for mode in modes}
    cases=[(mode,p,kernel) for mode in modes for p in policies for kernel in kernels]
    checks=[]
    samples=[]
    for seed,dtype in [(41,np.float64),(19,np.float32),(108,np.float32)]:
        x,weights=weights_and_input(a.length,a.width,seed,dtype)
        block=a.length//W.size
        local=x[R*block:(R+1)*block]
        ref=dense(x,weights,a.heads)[R*block:(R+1)*block]
        for mode,policy,kernel in cases:
            grid=grids[mode]
            result=grid.forward(local,weights,a.heads,policy,kernel)
            error=W.allreduce(float(np.max(np.abs(result-ref))),op=MPI.MAX)
            assert error<(1e-11 if dtype==np.float64 else 4e-5),(mode,policy,error)
            transferred=W.allreduce((grid.enter.rows+grid.leave.rows)*a.width*result.itemsize)
            kv_bytes=W.allreduce(0 if grid.peer==R else 2*2*block*a.width*result.itemsize)
            if R==0:
                checks.append(dict(mode=mode,policy=policy,seed=seed,dtype=dtype.__name__,error=error,
                    rows_two_boundaries=grid.boundary_rows,payload_bytes=transferred,kv_transpose_bytes=kv_bytes,
                    kernel=kernel,executed_pairs_minmax=grid.executed_range if kernel=='skip' else [grid.full_rect]*2,
                    valid_pairs_minmax=grid.visible_range))
    # Dataloader, setup and final error reporting excluded; both transfers and all math included.
    x,weights=weights_and_input(a.length,a.width,19,np.float32)
    block=a.length//W.size
    local=x[R*block:(R+1)*block]
    for rep in range(-1,a.rounds):
        order=cases.copy()
        random.Random(561+rep).shuffle(order)
        for position,(mode,policy,kernel) in enumerate(order):
            W.Barrier()
            start=MPI.Wtime()
            output=grids[mode].forward(local,weights,a.heads,policy,kernel)
            elapsed=W.allreduce(MPI.Wtime()-start,op=MPI.MAX)
            if R==0 and rep>=0:
                samples.append(dict(round=rep,order=position,mode=mode,policy=policy,kernel=kernel,
                                    max_rank_ms=1000*elapsed))
    for grid in grids.values():
        grid.close()
    if R==0:
        dst=ROOT/a.out
        dst.mkdir(exist_ok=True)
        result=dict(ranks=W.size,shape=[q,k,h],length=a.length,width=a.width,heads=a.heads,
            blocks=2,weights=24*a.width**2,threads_per_rank=1,
            affinity_cores=len(os.environ.get("C3_LOCAL_CPUS","").split(",")) if os.environ.get("C3_LOCAL_CPUS") else None,
            mpi= MPI.Get_library_version().split("\x00")[0].strip(),mpi4py=mpi4py.__version__,
            numpy=np.__version__,python=platform.python_version(),os=platform.system(),
            tile=a.tile,precision_timed="float32",checks=checks,samples=samples)
        suffix=f'_tile{a.tile}' if a.tile>1 else ''
        path=dst/f"mpi_{W.size}r_L{a.length}{suffix}.json"
        path.write_text(json.dumps(result,indent=1),encoding="utf8")
        print(path.name,len(checks),"correctness results",len(samples),"timings",flush=True)

if __name__=="__main__":
    main()

