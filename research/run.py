"""Verify a distribution or replay the research in a fresh offline directory."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent
SOURCE_FILES=('layout.py','proof_checks.py','locality.py','trace.py','mpi_forward.py','analyze.py')

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def check_manifest():
    lines=(ROOT/'MANIFEST.sha256').read_text(encoding='utf8').splitlines()
    for line in lines:
        expected,name=line.split('  ',1)
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or digest(path)!=expected:
            raise ValueError(f'File verification failed: {name}')
    print(f'Verified {len(lines)} manifest members.',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--verify',action='store_true',help='Verify the archive manifest without running MPI')
    ap.add_argument('--out',type=Path,help='New directory for replay results')
    args=ap.parse_args()
    if not __debug__:
        raise RuntimeError('Use Python with assertions enabled.')
    if args.verify:
        check_manifest()
        return
    launcher=shutil.which('mpiexec') or shutil.which('mpirun')
    if not launcher:
        raise SystemExit('A pre-existing local MPI runtime and mpi4py are required; inspect the archived results offline.')
    if args.out:
        dest=args.out.expanduser().resolve()
        dest.mkdir(parents=True,exist_ok=False)
    else:
        dest=Path(tempfile.mkdtemp(prefix='c3-reproduction-',dir=ROOT))
    for name in SOURCE_FILES:
        shutil.copyfile(ROOT/name,dest/name)
    for name in ('baseline','certificates'):
        shutil.copytree(ROOT/name,dest/name,ignore=shutil.ignore_patterns('__pycache__'))
    env=os.environ.copy()
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[key]='1'
    env.setdefault('MSMPI_PROGRESS_SPIN_LIMIT','10')
    env['MPLCONFIGDIR']=str(Path(tempfile.gettempdir())/'cube-mpl')
    env['PYTHONDONTWRITEBYTECODE']='1'
    if os.name=='nt' and 'C3_LOCAL_CPUS' not in env:
        import psutil
        eligible=psutil.Process().cpu_affinity()
        activity=psutil.cpu_percent(interval=.3,percpu=True)
        chosen=sorted(eligible,key=lambda cpu:activity[cpu])[:4]
        env['C3_LOCAL_CPUS']=','.join(map(str,chosen))
    print('Replay directory:',dest,flush=True)
    def run(command):
        subprocess.run(command,cwd=dest,env=env,check=True,timeout=180)
    for script in ('proof_checks.py','locality.py','trace.py'):
        run([sys.executable,'-B',script])
    for length,tile in [(128,1),(256,16)]:
        for n in (4,8):
            run([launcher,'-n',str(n),sys.executable,'-B','mpi_forward.py','--length',str(length),'--tile',str(tile)])
    run([sys.executable,'-B','analyze.py'])
    print('Replay complete. See data/audit.json in',dest,flush=True)

if __name__=='__main__':
    main()
