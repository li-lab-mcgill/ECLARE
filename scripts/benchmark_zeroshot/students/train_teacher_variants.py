"""
Degraded CLIP teachers for the teacher-ensemble experiments (user request 2026-11-11; R3.1 noisy paired teacher data, R2.1 / R3.3
cell types absent from the teachers' data): the harness CLIP teachers (clip/clip_zs.py, same code, seeds and features as
clip_teacher_nat08111004), trained on corrupted source data, for every ordered (source, target) pair of the four paired brain datasets.
  shuf   all source pairs broken (--shuffle_pairs 1): the teacher sees the source's RNA and ATAC distributions but no correct pair
  nomic  microglia and other immune nuclei removed from the source training nuclei (--drop_celltypes): the target's microglia are a
         cell type none of these teachers has seen
  ep20   teachers trained for 20 instead of 100 epochs (early-stopped experts)
  ctswap / ctswap2  confidently wrong: every coarse class (ctswap) or the two most abundant (ctswap2) paired with ATAC of another class
Leaves: $OUTPATH/clip_teacher_<mode>08111004/<target>/<source>/<rep> (teacher.pt, latents_target_eval.npz, scored as clip_teacher).
  python train_teacher_variants.py --mode shuf --reps 0 --gpus 1 2 3 4 5 7
"""
import os
import time
import subprocess
from argparse import ArgumentParser
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
ID = '08111004'
DATASETS = ['DLPFC_Anderson', 'Midbrain_Adams', 'DLPFC_Ma', 'PFC_Zhu']
PY = os.path.expanduser('~/.conda/envs/eclare_env/bin/python')
IMMUNE = ['Microglia', 'Micro', 'immune', 'Micro P2RY12 APBB1IP', 'Micro P2RY12 GLDN', 'Micro P2RY12 CCL3', 'Macro F13A1 COLEC12',
          'T SKAP1 CD247']
MODES = {'shuf': ['--shuffle_pairs', '1'], 'shuf50': ['--shuffle_pairs', '0.5'], 'nomic': ['--drop_celltypes'] + IMMUNE,
         'ep20': ['--epochs', '20'],
         ## confidently wrong teachers (2026-11-13): coarse cell classes paired with the wrong class (clip_zs --swap_celltypes)
         'ctswap': ['--swap_celltypes', 'all'], 'ctswap2': ['--swap_celltypes', 'top2']}  # ep20: early-stopped teachers (Horoi et al. 2025: undertrained experts may combine better)


def main():
    p = ArgumentParser()
    p.add_argument('--mode', required=True, choices=list(MODES))
    p.add_argument('--reps', nargs='+', type=int, default=[0])
    p.add_argument('--targets', nargs='+', default=DATASETS)
    p.add_argument('--gpus', nargs='+', required=True)
    a = p.parse_args()
    root = os.path.join(OUTPATH, f'clip_teacher_{a.mode}{ID}')
    os.makedirs(root, exist_ok=True)
    fh = open(os.path.join(root, 'driver.log'), 'a')
    env = dict(os.environ, OUTPATH=OUTPATH, PYTHONNOUSERSITE='1', OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               CUDA_DEVICE_ORDER='PCI_BUS_ID')
    env.setdefault('ZS_INPUTS', os.path.join(OUTPATH, 'zeroshot_inputs')); env.setdefault('DATAPATH', '/home/mcb/users/dmannk/scMultiCLIP/data')
    jobs = [(t, s, r) for r in a.reps for t in a.targets for s in DATASETS if s != t]
    jobs = [j for j in jobs if not os.path.exists(os.path.join(root, j[0], j[1], str(j[2]), 'done'))]

    def say(msg):
        line = f'{datetime.now():%H:%M:%S} {msg}'; print(line, flush=True); fh.write(line + '\n'); fh.flush()
    say(f'{a.mode}: {len(jobs)} teachers to train on gpus {a.gpus}')
    free, running, claimed = list(a.gpus), {}, []
    while jobs or running:
        for g, (proc, leaf, stage) in list(running.items()):
            if proc.poll() is None:
                continue
            del running[g]
            if proc.returncode != 0:
                say(f'FAILED {stage} {os.path.relpath(leaf, root)} (exit {proc.returncode})')
                if not g.startswith('cpu'):
                    free.append(g)
                continue
            if stage == 'train':  # score on CPU, keep the GPU slot free
                ev = subprocess.Popen([PY, os.path.join(BENCH, 'evaluate_latents.py'), '--leaf', leaf, '--method', 'clip_teacher', '--native'],
                                      stdout=open(os.path.join(leaf, 'log_eval.txt'), 'w'), stderr=subprocess.STDOUT,
                                      env=dict(env, CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2'))
                running[f'cpu{id(ev)}'] = (ev, leaf, 'score')
                free.append(g)
            else:
                say(f'done {os.path.relpath(leaf, root)}')
        while jobs and free:
            t, s, r = jobs.pop(0)
            leaf = os.path.join(root, t, s, str(r)); os.makedirs(leaf, exist_ok=True)
            try:  # claim: exclusive creation of the run log (another instance has started this teacher otherwise)
                fd = os.open(os.path.join(leaf, 'log_run.txt'), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                say(f'skipped {os.path.relpath(leaf, root)} (claimed by another instance)'); claimed.append(leaf); continue
            g = free.pop(0)
            cmd = [PY, os.path.join(BENCH, 'clip', 'clip_zs.py'), '--source', s, '--target', t, '--rep', str(r), '--outdir', leaf,
                   '--save_teacher'] + MODES[a.mode]
            proc = subprocess.Popen(cmd, stdout=os.fdopen(fd, 'w'), stderr=subprocess.STDOUT, env=dict(env, CUDA_VISIBLE_DEVICES=g))
            running[g] = (proc, leaf, 'train')
        time.sleep(10)
    ## teachers claimed by another instance: wait for them (up to 3 h), so that a chain calling this script trains its students only
    ## once every requested teacher exists
    t0 = time.time()
    while claimed and time.time() - t0 < 3 * 3600:
        claimed = [l for l in claimed if not os.path.exists(os.path.join(l, 'done'))]
        if claimed:
            time.sleep(30)
    if claimed:
        say(f'gave up waiting for {len(claimed)} teachers claimed by another instance')
    say('all done')


if __name__ == '__main__':
    main()
