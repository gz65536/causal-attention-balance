"""Retest a two-block crossover under nested, finite strategy sets."""
import csv
from collections import Counter, defaultdict
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np
from layout import make_plan, rank_order, valid_pairs

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"baseline"))
from model import Mesh, core_events, physical_matrix, ownership, placements, traffic
from matched import link_budgets
from sweep import CFG

L=2048
PRIORS=(.10,.20,.25,.30,1/3,.37,.40,.43,.45,.46,.47,.48,.49,.50,.53,.55,.60,.70,.85)
POLICIES=("replicate","shard","transpose")
OUT=ROOT/"data"


def expansions(shape):
    seen=set()
    basic=list(placements(shape))
    for label,place in basic:
        seen.add(tuple(place))
        yield label,place,True
    fold=rank_order(shape,True)
    for label,place in basic:
        perm=place[fold]
        if tuple(perm) not in seen:
            seen.add(tuple(perm))
            yield "fold-"+label,perm,False


def templates(shape):
    q,k,h=shape
    owner=np.arange(L)//(L//64)
    seed=(owner//h)*h
    prep=(owner//(k*h),(owner//h)%k,owner,seed,seed)
    matrices=[]
    ids={}
    def identify(mat):
        key=hashlib.sha256(mat.tobytes()).digest()
        if key not in ids:
            ids[key]=len(matrices)
            matrices.append(mat)
        return ids[key]
    data={}
    for order,consumer,policy,alg in itertools.product(
            ("contiguous","striped","joint"),("local","tensor"),POLICIES,("recursive","ring")):
        _,net,local,mem,_,_=core_events(CFG,L,1,shape,order,consumer,policy,alg,
                                        prepared=prep if order=="joint" else None)
        collapsed=defaultdict(Counter)
        for label,m in net:
            collapsed[label][identify(m)]+=1
        data[order,consumer,policy,alg]=collapsed,sum(local.values())-local["attention"],mem
    kv=np.zeros((64,64))
    if q==k:
        ranks=np.arange(64)
        i,j,l=np.unravel_index(ranks,shape)
        kv[ranks,np.ravel_multi_index((j,i,l),shape)]=2*(L//64)*CFG["width"]*CFG["bytes"]
    return matrices,data,identify(kv)


def routed(m,mesh,inv):
    p=m.copy()
    np.fill_diagonal(p,0)
    flat=p.ravel()
    transfer=np.bincount(mesh.edge,weights=flat[mesh.pair],minlength=mesh.dims*128)
    endpoint=max(p.sum(0).max(),p.sum(1).max())
    return CFG["hop_us"]*mesh.hops[flat>0].max(initial=0)+np.maximum((transfer*inv).max(1),
                                                                    endpoint/(1000*CFG["port_GBs"]))


def run():
    OUT.mkdir(exist_ok=True)
    best={}
    raw_count=0
    fields=["geometry","z_prior","z_share","envelope","policy","chosen_policy","us","layout","placement","ownership",
            "consumer","collective","boundary_us","attention_comms_us","wo_comms_us","peak_bytes",
            "peak_pairs","moved_one_interface","collective_selection"]
    raw_fields=["geometry","layout","placement","base_placement","ownership","consumer","policy",
                "peak_bytes","peak_pairs","moved_one_interface","z_priors","mixed_us","uniform_min_us"]
    with gzip.open(OUT/"trace_candidates.csv.gz","wt",encoding="utf8",newline="") as f:
        dump=csv.writer(f)
        dump.writerow(raw_fields)
        for geometry in ((8,8),(4,4,4)):
            dim=len(geometry)
            mesh=Mesh(geometry)
            zs=[0.] if dim==2 else PRIORS
            budget=[link_budgets(mesh,z) for z in zs]
            inv=1/np.array([x for x,_ in budget])/1000
            shares=[a[-1] if dim==3 else 0. for _,a in budget]
            for shape in map(tuple,CFG["layouts"]):
                q,k,h=shape
                d,b=CFG["width"],CFG["bytes"]
                physical_owner=np.arange(L)//(L//64)
                mats,tpl,kv_id=templates(shape)
                for placement,place,base in expansions(shape):
                    costs=[routed(physical_matrix(m,place),mesh,inv) for m in mats]
                    ready={}
                    for key,(stages,local,mem) in tpl.items():
                        ready[key]=({lab:sum(n*costs[i] for i,n in counts.items())
                                      for lab,counts in stages.items()},local,mem)
                    modes=["contiguous","striped","native","repaired","rank_mirror"]
                    if q==k:
                        modes.append("cyclic")
                    for mode in modes:
                        order=mode if mode in ("contiguous","striped") else "joint"
                        if order=="joint":
                            plan=make_plan(L,shape,mode,place=place)
                            own,qi,kj=plan.owner,plan.qi,plan.kj
                        else:
                            qi,kj,logical,*_=ownership(L,shape,order)
                            own=place[logical]
                        moved=np.count_nonzero(physical_owner!=own)
                        boundary=traffic(physical_owner,own,d*b)
                        io=routed(boundary,mesh,inv)+routed(boundary.T,mesh,inv)
                        if moved:
                            io+=8*(L//64)*d*b/(CFG["hbm_TB"]*1e6)
                        peak=int(valid_pairs(qi,kj,q,k).max())
                        qr=L//q*(d//h)*b
                        kr=2*(L//k)*(d//h)*b
                        state=L//q*(d//h+2*(CFG["heads"]//h))*CFG["accumulator_bytes"]
                        att=CFG["blocks"]*max(peak*(4*d//h+5*(CFG["heads"]//h))/(CFG["rate_TF"]*1e6),
                                               (qr+kr+state)/(CFG["hbm_TB"]*1e6))
                        cy=(mode=="cyclic" and q>1)
                        extra=CFG["blocks"]*(costs[kv_id]+8*(L//64)*d*b/(CFG["hbm_TB"]*1e6)) if cy else 0.
                        for consumer,policy in itertools.product(("local","tensor"),POLICIES):
                            rs,local,mem=ready[order,consumer,policy,"recursive"]
                            ring,_,_=ready[order,consumer,policy,"ring"]
                            assert set(rs)==set(ring)
                            mix={lab:np.minimum(rs[lab],ring[lab]) for lab in rs}
                            net=sum(mix.values())
                            common=io+att+local+extra
                            mixed=common+net
                            uniform=common+np.minimum(sum(rs.values()),sum(ring.values()))
                            mem+=4*(L//64)*d*b if cy else 0
                            raw_count+=1
                            dump.writerow([dim,"x".join(map(str,shape)),placement,int(base),mode,consumer,policy,
                                mem,peak,moved," ".join(map(str,zs)),
                                " ".join(f"{v:.9f}" for v in mixed)," ".join(f"{v:.9f}" for v in uniform)])
                            envelopes=[("expanded",policy,mixed),("expanded","best",mixed)]
                            if base and order!="joint":
                                envelopes.extend([("legacy_mixed",policy,mixed),("legacy_mixed","best",mixed)])
                                if policy!="transpose":
                                    envelopes.extend([("legacy_uniform",policy,uniform),("legacy_uniform","best",uniform)])
                            for stage,policykey,total in envelopes:
                                for i,z in enumerate(zs):
                                    key=(dim,z,stage,policykey)
                                    if key in best and best[key]["us"]<=total[i]:
                                        continue
                                    if stage=="legacy_uniform":
                                        method="recursive" if sum(rs.values())[i]<=sum(ring.values())[i] else "ring"
                                        choices=rs if method=="recursive" else ring
                                        descr=method
                                    else:
                                        method="per_stage"
                                        choices=mix
                                        descr=" ".join(lab for lab in rs if ring[lab][i]<rs[lab][i]) or "all_recursive"
                                    best[key]=dict(geometry=dim,z_prior=z,z_share=shares[i],envelope=stage,policy=policykey,chosen_policy=policy,
                                         us=total[i],layout="x".join(map(str,shape)),placement=placement,ownership=mode,
                                         consumer=consumer,collective=method,boundary_us=io[i],
                                         attention_comms_us=sum(choices.get(lab,np.zeros(len(zs)))[i] for lab in
                                                                ("q_broadcast","kv_broadcast","state_merge")),
                                         wo_comms_us=sum(choices.get(lab,np.zeros(len(zs)))[i] for lab in
                                                         ("wo_scatter","wo_gather","head_transpose")),
                                         peak_bytes=mem,peak_pairs=peak,moved_one_interface=moved,
                                         collective_selection=descr)
    with (OUT/"trace_best.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(best[k] for k in sorted(best))
    expected={(2,"replicate"):247.01425146166926,(2,"shard"):232.48422642932474,
              (3,"replicate"):252.37,(3,"shard"):223.41}
    for (dim,policy),want in expected.items():
        got=best[dim,.47 if dim==3 else 0.,"legacy_uniform",policy]["us"]
        assert abs(got-want)<.006,(dim,policy,got,want)
    print(raw_count,"distinct candidate records;",len(best),"envelope entries",flush=True)

if __name__=="__main__":
    run()

