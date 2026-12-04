"""Score the per-epoch snapshots (latents_target_eval_ep<E>.npz, student_native.py --save_epochs) of the '+val' leaves: each snapshot is copied to a
sibling leaf <config>__ep<E> and scored with evaluate_latents.py --native (iLISI, NMI, ARI, ASW, 1-FOSCTTM on paired targets). Resumable.
  python score_epoch_snapshots.py [--root DIR] [--procs 6]"""
import os, glob, shutil, subprocess, sys
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); BENCH = os.path.dirname(HERE)
OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
p = ArgumentParser(); p.add_argument('--root', default=os.path.join(OUTPATH, 'student_regime')); p.add_argument('--procs', type=int, default=6); a = p.parse_args()
env = dict(os.environ, CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2', MKL_THREADING_LAYER='GNU', PYTHONNOUSERSITE='1')
jobs = []
for f in sorted(glob.glob(os.path.join(a.root, 'eclare_*+val', '*', '*', '*', 'latents_target_eval_ep*.npz'))):
    leaf = os.path.dirname(f); rel = os.path.relpath(leaf, a.root).split(os.sep); name = rel[0]; E = os.path.basename(f)[len('latents_target_eval_ep'):-4]
    sib = os.path.join(a.root, f'{name}__ep{E}', *rel[1:]); os.makedirs(sib, exist_ok=True)
    if not os.path.exists(os.path.join(sib, 'done')):
        shutil.copy(f, os.path.join(sib, 'latents_target_eval.npz')); jobs.append((sib, f'{name}__ep{E}'))
def run(j):
    sib, name = j
    return subprocess.run([sys.executable, os.path.join(BENCH, 'evaluate_latents.py'), '--leaf', sib, '--method', name, '--native'], env=env,
                          stdout=open(os.path.join(sib, 'log_eval.txt'), 'w'), stderr=subprocess.STDOUT).returncode
with ThreadPoolExecutor(a.procs) as ex: rc = list(ex.map(run, jobs))
print(f'scored {len(jobs)} snapshots, failures {sum(r != 0 for r in rc)}')
