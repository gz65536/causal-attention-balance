"""Cross-check the archived witnesses independently and build reported summaries."""
from collections import defaultdict
from pathlib import Path
import csv
import gzip
import itertools
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from trace import CFG, L, Mesh, OUT, ROOT, link_budgets, routed
from sweep import references

def write(name,rows):
    with (OUT/name).open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def locality_proof():
    cases=json.loads((OUT/"locality.json").read_text())
    for c in cases:
        loc=list(itertools.product(*[range(s) for s in c['mesh']]))
        n=len(loc)
        d=lambda a,b:sum(abs(x-y) for x,y in zip(loc[a],loc[b]))
        if c["status"]=="infeasible":
            assert c["limit"]==1 and c["h"]==4
            continue
        groups=c["groups"]
        assert sorted(a for g in groups for a in g)==list(range(n))
        assert all(len(g)==c["h"] for g in groups)
        assert max(d(a,b) for g in groups for a in g for b in g)<=c['limit']
        owner={a:i for i,g in enumerate(groups) for a in g}
        lower=sum(d(a,n-a-1)>c['limit'] for a in range(n//2))
        split=sum(owner[a]!=owner[n-a-1] for a in range(n//2))
        assert split==lower==c['distance_lower_pairs']==c['witness_split_pairs']
    return cases


def check_trace():
    envelope={}
    restricted={}
    records=0
    with gzip.open(OUT/"trace_candidates.csv.gz","rt",encoding="utf8",newline="") as f:
        for x in csv.DictReader(f):
            records+=1
            dim=int(x["geometry"])
            z=list(map(float,x["z_priors"].split()))
            mixed=list(map(float,x["mixed_us"].split()))
            uniform=list(map(float,x["uniform_min_us"].split()))
            assert len(z)==len(mixed)==len(uniform)
            for zz,t,u in zip(z,mixed,uniform):
                assert t<=u+1e-8
                pol=x['policy']
                groups=[('expanded',t)]
                if x['base_placement']=='1' and x['ownership'] in ('contiguous','striped'):
                    groups.append(('legacy_mixed',t))
                    if pol!='transpose':
                        groups.append(('legacy_uniform',u))
                for name,tm in groups:
                    for policy in ('best',pol):
                        key=(dim,zz,name,policy)
                        envelope[key]=min(envelope.get(key,np.inf),tm)
                if x['layout'] in ('64x1x1','8x8x1','4x4x4') and zz in (0.,.47):
                    key=(dim,zz,x['layout'])
                    if key not in restricted or t<restricted[key]["us"]:
                        restricted[key]=dict(geometry=dim,z_prior=zz,layout=x['layout'],us=t,policy=pol,
                                             ownership=x['ownership'],place=x['placement'],peak_bytes=x['peak_bytes'])
    with (OUT/'trace_best.csv').open(encoding='utf8',newline='') as f:
        best=list(csv.DictReader(f))
    for x in best:
        key=int(x['geometry']),float(x['z_prior']),x['envelope'],x['policy']
        assert abs(envelope.pop(key)-float(x['us']))<1.1e-9
    assert not envelope
    write("fixed_layouts.csv",list(restricted.values()))
    return records,best


def replicated_controls():
    ref=[]
    for shape in [(8,8),(4,4,4)]:
        mesh=Mesh(shape)
        for z in ([0.] if len(shape)==2 else [1/3,.47]):
            cap,_=link_budgets(mesh,z)
            for batch in [1,64]:
                for name,local,_,mem in references(L,batch,mesh,np.full((1,len(shape)),25.)):
                    active=1 if name=='single' else min(batch,64)
                    mat=np.zeros((64,64))
                    for seq in range(batch):
                        mat[:,seq%active]+=(L//64)*CFG['width']*CFG['bytes']
                    copy=8*max(mat.sum(0).max(),mat.sum(1).max())/(CFG['hbm_TB']*1e6)
                    io=float(sum(routed(m,mesh,(1/cap/1000)[None,:])[0] for m in [mat,mat.T]))+copy
                    ref.append(dict(dim=len(shape),z_prior=z,batch=batch,method=name,device_us=local,
                                    canonical_io_us=io,total_us=local+io,peak_bytes=mem))
    write('replicated_controls.csv',ref)


def mpi_evidence():
    summaries=[]
    contrasts=[]
    cases=samples=0
    fp64=fp32=0.
    for path in sorted(OUT.glob("mpi_*r_L*.json")):
        raw=json.loads(path.read_text())
        n=raw['length']
        h=raw['ranks']//4
        for x in raw['checks']:
            cases+=1
            sbytes=8 if x['dtype']=='float64' else 4
            assert x['rows_two_boundaries']*raw['width']*sbytes==x['payload_bytes']
            if x['mode']=='folded':
                assert x['rows_two_boundaries']==(n if h==1 else 0)
                assert x['valid_pairs_minmax']==[n*(n+1)//8]*2
            if x['mode']=='native':
                assert x['rows_two_boundaries']==0
            if x['mode']=='cyclic':
                assert x['kv_transpose_bytes']==2*n*raw['width']*sbytes
            if sbytes==8:
                fp64=max(fp64,x['error'])
            else:
                fp32=max(fp32,x['error'])
        times=defaultdict(dict)
        for s in raw['samples']:
            key=s['mode'],s['policy'],s.get('kernel','dense')
            assert s['round'] not in times[key]
            times[key][s['round']]=s['max_rank_ms']
            samples+=1
        for (mode,policy,kernel),rounds in times.items():
            assert sorted(rounds)==list(range(len(rounds)))
            t=np.array(list(rounds.values()))
            summaries.append(dict(ranks=raw['ranks'],length=n,mode=mode,policy=policy,kernel=kernel,
                n=len(t),min_ms=t.min(),q25_ms=np.quantile(t,.25),median_ms=np.median(t),
                q75_ms=np.quantile(t,.75),max_ms=t.max()))
        for policy in sorted(set(k[1] for k in times)):
            for kernel in sorted(set(k[2] for k in times)):
                a=times['native',policy,kernel]
                b=times['folded',policy,kernel]
                diff=[b[i]-a[i] for i in sorted(a)]
                contrasts.append(dict(ranks=raw['ranks'],length=n,policy=policy,kernel=kernel,
                    median_paired_fold_minus_native_ms=float(np.median(diff)),fold_faster=sum(dd<0 for dd in diff),
                    rounds=len(diff),paired_differences_ms=diff))
    write("mpi_summary.csv",summaries)
    (OUT/'mpi_paired.json').write_text(json.dumps(contrasts,indent=1),encoding='utf8')
    return dict(checks=cases,timed_forwards=samples,max_abs_fp32=fp32,max_abs_fp64=fp64)


def figures(local,best):
    style={'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
           'axes.labelcolor':'#172f3c','xtick.color':'#314854','ytick.color':'#314854'}
    with plt.rc_context(style):
        from layout import valid_pairs
        proof=json.loads((OUT/'proof_checks.json').read_text())
        witness=next(x['witness'] for x in proof['enumeration'] if (x['q'],x['k'],x['h'])==(2,2,1))
        fig,axes=plt.subplots(1,3,figsize=(6.9,1.86),layout='constrained')
        for ax,(word,title) in zip(axes,[(list(range(4)),'One lane • row-major'),(witness,'One lane • best peak'),
                               ([0,1,2,3,3,2,1,0],'Two lanes • folded')]):
            c=np.repeat(word,128//len(word))
            w=valid_pairs(c//2,c%2,2,2)
            ax.imshow(w,cmap='GnBu',vmin=0,vmax=4000)
            for (i,j),v in np.ndenumerate(w):
                ax.text(j,i,f'{v:,}',ha='center',va='center',fontsize=11,color='white' if v>2600 else '#122f39')
            ax.set(xticks=[0,1],xticklabels=['K0','K1'],yticks=[0,1],yticklabels=['Q0','Q1'],title=title)
            ax.title.set_fontsize(9.5)
            ax.tick_params(length=0,labelsize=8.5)
            for spine in ax.spines.values():
                spine.set_visible(False)
        fig.savefig(OUT/'parity.png',dpi=205)
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(6.9,2.35),layout='constrained')
        for shape,label,color,marker in [([8,8],'8 × 8 plane','#a35216','s'),
                                         ([4,4,4],'4 × 4 × 4 cube','#086477','o')]:
            rr=[r for r in local if r['mesh']==shape and r['h']==4 and r['groups']]
            ax.plot([x['limit'] for x in rr],[100*x['moved_fraction'] for x in rr],label=label,
                    color=color,marker=marker,ms=3.8,lw=1.7,drawstyle='steps-post')
        ax.set(xlabel='Maximum within-cell distance D (mesh hops)',ylabel='Minimum moved rows (%)',
               xlim=(1.8,14.3),ylim=(-2,53),xticks=[2,3,5,7,9,11,14],yticks=[0,12.5,25,37.5,50])
        ax.grid(axis='y',alpha=.18)
        ax.legend(frameon=False,loc='upper right',ncols=2,fontsize=9)
        fig.savefig(OUT/'locality.png',dpi=205)
        plt.close(fig)
        fig,(ax,zoom)=plt.subplots(1,2,figsize=(6.9,2.48),layout='constrained',gridspec_kw={'width_ratios':[1.25,1.]})
        for stage,policy,name,col,m in [('legacy_uniform','replicate','Uniform / replicate','#a35216','s'),
                ('legacy_mixed','replicate','Per stage / replicate','#945476','^'),
                ('expanded','best','Full search / best output','#086477','o')]:
            rows=[x for x in best if x['envelope']==stage and x['policy']==policy]
            p=float(next(x['us'] for x in rows if x['geometry']=='2'))
            cube=sorted((float(x['z_share'])*100,100*(float(x['us'])/p-1)) for x in rows if x['geometry']=='3')
            ax.plot(*zip(*cube),label=name,color=col,marker=m,ms=3,lw=1.35)
            zoom.plot(*zip(*cube),color=col,marker=m,ms=3,lw=1.35)
        for plot in [ax,zoom]:
            plot.axhline(0,color='#303a40',lw=.85)
            plot.axvline(45.4848,color='#78868b',ls=':',lw=.9)
            plot.grid(axis='y',alpha=.18)
        ax.set(ylabel='Cube time vs. plane (%)',xticks=[20,40,60,80])
        zoom.set(xlim=(39,51.5),ylim=(-25,12),xticks=[40,45,50],yticks=[-20,-10,0,10],title='Near the original crossover')
        zoom.title.set_fontsize(9)
        fig.supxlabel('Cube bandwidth assigned to its third axis (%)',fontsize=10)
        ax.legend(frameon=False,fontsize=7,loc='upper left')
        fig.savefig(OUT/'crossover.png',dpi=205)
        plt.close(fig)


def main():
    local=locality_proof()
    count,best=check_trace()
    replicated_controls()
    stats=mpi_evidence()
    figures(local,best)
    p=json.loads((OUT/'proof_checks.json').read_text())
    hand={}
    for name,label in [('contiguous',np.arange(2048)//512),('interleaved',np.arange(2048)%4)]:
        counts=np.column_stack([np.bincount(label,weights=np.cumsum(label==j),minlength=4) for j in range(4)])
        hand[name]=dict(empty_ranks=4*int(np.count_nonzero(counts==0)),max_pairs=int(counts.max()))
    assert hand=={'contiguous':{'empty_ranks':24,'max_pairs':262144},'interleaved':{'empty_ranks':0,'max_pairs':131328}}
    receipt=dict(exhaustive_ownerships=sum(x['distinct'] for x in p['enumeration']),
        assignment_oracles=len(p['assignment_oracle'])+len(p['heterogeneous_oracle']),
        construction_cases=len(p['construction']),feasible_locality_certificates=sum(bool(x['groups']) for x in local),
        infeasible_by_bipartition=sum(not x['groups'] for x in local),trace_candidates=count,
        envelope_rows=len(best),whole_chunk_hand_check=hand,**stats)
    assert stats['checks']==108 and stats['timed_forwards']==252
    (OUT/'audit.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
    print(receipt)

if __name__=='__main__':
    main()

