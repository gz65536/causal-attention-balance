"""Enumerate plans and report envelopes. All times are model microseconds."""
import csv
import gzip
import json
import itertools
from pathlib import Path
import numpy as np
from model import Mesh, boundary, core_events, physical_matrix, placements, traffic

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"data"
CFG = json.loads((ROOT/"config.json").read_text())


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scenario_rates(shape):
    port = CFG["port_GBs"]
    if len(shape)==2:
        return [(0.0, np.array([port/4]*2))]
    return [(z,np.array([port*(1-z)/4,port*(1-z)/4,port*z/2]))
            for z in CFG["z_fraction"]]


def stage_times(metrics, rates):
    hops, loads, endpoint = metrics
    # GB/s to bytes/us. Endpoint port model counts send and receive independently.
    return hops*CFG["hop_us"]+np.maximum((loads/rates).max(axis=1)/1000,
                                        endpoint/(1000*CFG["port_GBs"]))


def references(length,batch,mesh,rates):
    d,H=CFG["width"],CFG["heads"]
    rows=[]
    for method in ("single","data_parallel"):
        active=1 if method=="single" else min(64,batch)
        batches=(batch+active-1)//active
        n=length*batches
        pairs=batches*length*(length+1)//2
        # Eight weight matrices counting packed QKV and the two FFN matrices by size.
        b=CFG["bytes"]
        def roof(flops,bytes_):
            return max(flops/(CFG["rate_TF"]*1e6),bytes_/(CFG["hbm_TB"]*1e6))
        token=n*d*b
        block=(roof(8*n*d,2*token)+roof(6*n*d*d,3*d*d*b+4*token)
               +roof(pairs*(4*d+5*H),3*token+n*(d+2*H)*4)
               +roof(2*n*d*d,d*d*b+2*token)+roof(10*n*d,5*token)
               +2*roof(8*n*d*d,4*d*d*b+5*token)+roof(4*n*d,8*token)
               +roof(n*d,3*token))
        mat=np.zeros((64,64))
        for i in range(batch):
            mat[:,i%active]+=length//64*d*b
        # Packed contiguous segments per source; charge both endpoint copies at both boundaries.
        copy=8*max(mat.sum(0).max(),mat.sum(1).max())/(CFG["hbm_TB"]*1e6) if np.any(mat-np.diag(mat.diagonal())) else 0
        transfer=sum(stage_times(mesh.metrics(m),rates) for m in (mat,mat.T))
        peak=2*12*d*d*b+max(10*token,3*token+3*n*(d+2*H)*4+64*64*4)
        rows.append((method,2*block,transfer+copy,peak))
    return rows


def run():
    OUT.mkdir(exist_ok=True)
    best, refs = {}, []
    with gzip.open(OUT/"candidate_stages.jsonl.gz","wt",encoding="utf8") as raw:
        for shape in ((8,8),(4,4,4)):
            mesh=Mesh(shape)
            zr=scenario_rates(shape)
            zs=[v for v,_ in zr]
            rates=np.stack([r for _,r in zr])
            for length,batch in [(n,1) for n in CFG["lengths"]]+[(CFG["batch64_length"],64)]:
                dim=len(shape)
                for name,local,io,peak in references(length,batch,mesh,rates):
                    for z,t in zip(zs,io):
                        refs.append(dict(dim=dim,z=z,L=length,B=batch,method=name,device_us=local,
                                         boundary_us=t,total_us=local+t,peak_bytes=peak))
                for layout in map(tuple,CFG["layouts"]):
                    for order in CFG["orders"]:
                        for mapname,place in placements(layout):
                            cache={}
                            for cons,algorithm in itertools.product(CFG["consumers"],("recursive","ring")):
                                for policy in CFG["policies"]:
                                    owner,stages,local,peak,busy,empty=core_events(
                                        CFG,length,batch,layout,order,cons,policy,algorithm)
                                    mats=boundary(length,batch,owner,place,CFG["bytes"]*CFG["width"])
                                    events={}
                                    def add(label,m,physical=False):
                                        key=(physical,m.tobytes())
                                        if key not in cache:
                                            cache[key]=mesh.metrics(m if physical else physical_matrix(m,place))
                                        hops,loads,port=cache[key]
                                        if hops:
                                            signature=(label,int(hops),tuple(map(int,loads)),int(port))
                                            events[signature]=events.get(signature,0)+1
                                    for m in mats:
                                        add("boundary",m,True)
                                    for label,m in stages:
                                        add(label,m)
                                    if np.any(place[owner] != np.arange(length)//(length//64)):
                                        local["boundary_pack"]=8*batch*length/64*CFG["width"]*CFG["bytes"]/(CFG["hbm_TB"]*1e6)
                                    labels={}
                                    for (label,hops,loads,port),count in events.items():
                                        us=count*stage_times((hops,np.array(loads),port),rates)
                                        labels[label]=labels.get(label,0)+us
                                    total=sum(local.values())+sum(labels.values(),np.zeros(len(zs)))
                                    meta=dict(dim=dim,L=length,B=batch,layout="x".join(map(str,layout)),
                                              order=order,placement=mapname,consumer=cons,policy=policy,collective=algorithm,
                                              peak_bytes=peak,max_pairs=busy,empty=empty)
                                    ev=[[n,h,list(a),e,c] for (n,h,a,e),c in events.items()]
                                    raw.write(json.dumps([meta,local,ev],separators=(",",":"))+"\n")
                                    pools=["best"]
                                    if layout==(4,4,4): pools.append("fixed444")
                                    if layout==(64,1,1): pools.append("sequence")
                                    if layout==(8,1,8): pools.append("seq_head")
                                    for i,z in enumerate(zs):
                                        for pool in pools:
                                            key=dim,length,batch,z,policy,pool
                                            if key in best and best[key]["total_us"]<=total[i]:
                                                continue
                                            times={n:float(v[i]) for n,v in labels.items()}
                                            best[key]=dict(**meta,z=z,pool=pool,total_us=float(total[i]),
                                                local_us=sum(local.values()),network_us=sum(times.values()),
                                                attn_net_us=sum(times.get(n,0) for n in
                                                    ("q_broadcast","kv_broadcast","state_merge")),
                                                wo_net_us=sum(times.get(n,0) for n in ("wo_scatter","wo_gather")),
                                                qkv_exchange_us=times.get("qkv_exchange",0),
                                                boundary_us=times.get("boundary",0))
    write_csv(OUT/"best.csv", list(best.values()))
    write_csv(OUT/"references.csv",refs)


if __name__=="__main__":
    run()

