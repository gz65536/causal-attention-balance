"""Sensitivity with identical *actual* link capacity at every router in both directions."""
import csv
import itertools
import gzip
import json
import numpy as np
from model import Mesh, core_events, boundary, physical_matrix, placements
from sweep import CFG, OUT, write_csv


def link_budgets(mesh,z):
    # Positive symmetric scaling of each existing undirected edge; send/receive marginals match.
    shape=mesh.shape
    ids=np.arange(64)
    locations=np.array(np.unravel_index(ids,shape)).T
    adj=np.zeros((64,64))
    index=[]
    priors=[.5,.5] if len(shape)==2 else [(1-z)/2,(1-z)/2,z]
    for axis,extent in enumerate(shape):
        for sign in (-1,1):
            nbr=locations.copy()
            nbr[:,axis]+=sign
            ok=(nbr[:,axis]>=0)&(nbr[:,axis]<extent)
            src=ids[ok]
            dst=np.ravel_multi_index(nbr[ok].T,shape)
            adj[src,dst]=priors[axis]
            index.append((axis,(axis*2+int(sign>0))*64+src,src,dst))
    s=np.ones(64)
    for _ in range(30000):
        marginal=s*(adj@s)
        if max(abs(marginal-100))<1e-8:
            break
        s*=np.sqrt(100/marginal)
    capacity=s[:,None]*adj*s[None,:]
    assert np.allclose(capacity,capacity.T) and max(abs(capacity.sum(1)-100))<1e-7
    vector=np.full(len(shape)*128,np.inf)
    axis_total=np.zeros(len(shape))
    for a,idx,i,j in index:
        vector[idx]=capacity[i,j]
        axis_total[a]+=sum(capacity[i,j])
    return vector,axis_total/6400


def run():
    length,batch=2048,1
    best={}
    budgets=[]
    fixed={}
    with gzip.open(OUT/"matched_port_candidates.csv.gz","wt",newline="",encoding="utf8") as fout:
        writer=csv.writer(fout)
        writer.writerow(["dim","order","layout","placement","collective","consumer","policy",
                         "cube_axis_prior","total_us","attention_exchange_us","wo_us"])
        for shape in ((8,8),(4,4,4)):
            mesh=Mesh(shape)
            zs=[0.] if len(shape)==2 else sorted(set([round(v,2) for v in np.arange(.04,.901,.01)]+[1/3]))
            zs=np.array(zs)
            caps=[]
            for z in zs:
                v,share=link_budgets(mesh,z)
                caps.append(v)
                budgets.append(dict(dim=len(shape),prior=z,realized_z=share[-1] if len(shape)==3 else 0.,
                                    min_link_GBs=float(v.min()),max_link_GBs=float(v[np.isfinite(v)].max())))
            invcap=1/np.array(caps)/1000
            for layout in map(tuple,CFG["layouts"]):
                for order in CFG["orders"]:
                    for method,place in placements(layout):
                        cache={}
                        for cons,policy,algorithm in itertools.product(
                                CFG["consumers"],CFG["policies"],("recursive","ring")):
                            owner,stages,local,peak,_,_=core_events(CFG,length,batch,layout,order,cons,policy,algorithm)
                            mats=boundary(length,batch,owner,place,CFG["bytes"]*CFG["width"])
                            if np.any(place[owner] != np.arange(length)//(length//64)):
                                local["boundary_pack"]=8*batch*length/64*CFG["width"]*CFG["bytes"]/(CFG["hbm_TB"]*1e6)
                            totals={}
                            def add(label,m,physical=False):
                                key=physical,m.tobytes()
                                if key not in cache:
                                    p=m.copy() if physical else physical_matrix(m,place)
                                    np.fill_diagonal(p,0)
                                    flat=p.ravel()
                                    load=np.bincount(mesh.edge,weights=flat[mesh.pair],minlength=mesh.dims*128)
                                    h=mesh.hops[flat>0].max(initial=0)
                                    ep=max(p.sum(0).max(),p.sum(1).max())
                                    cache[key]=CFG["hop_us"]*h+np.maximum((load*invcap).max(1),ep/100000)
                                totals[label]=totals.get(label,0)+cache[key]
                            for m in mats:
                                add("boundary",m,True)
                            for label,m in stages:
                                add(label,m)
                            total=sum(local.values())+sum(totals.values())
                            att=sum(totals.get(label,0) for label in ("q_broadcast","kv_broadcast","state_merge"))+np.zeros(len(zs))
                            wo=sum(totals.get(label,0) for label in ("wo_gather","wo_scatter"))+np.zeros(len(zs))
                            lname="x".join(map(str,layout))
                            for i,z in enumerate(zs):
                                row=dict(dim=len(shape),prior=z,policy=policy,total_us=total[i],attention_us=att[i],
                                    wo_us=wo[i],other_us=total[i]-att[i]-wo[i],peak_bytes=peak,
                                    layout=lname,order=order,placement=method,collective=algorithm,consumer=cons)
                                writer.writerow([len(shape),order,lname,method,algorithm,cons,policy,z,
                                                 total[i],att[i],wo[i]])
                                key=len(shape),z,policy
                                if key not in best or total[i]<best[key]["total_us"]:
                                    best[key]=row
    write_csv(OUT/"matched_port_best.csv",list(best.values()))
    write_csv(OUT/"matched_port_links.csv",budgets)

if __name__=="__main__":
    run()

