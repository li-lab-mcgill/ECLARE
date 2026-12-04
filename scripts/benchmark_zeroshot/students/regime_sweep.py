"""
Student training-regime sweep (user request 2026-11-09; R1.3 lambda / objective ablations, R3.4): which KD-CLIP / ECLARE training
regime gives students that mix modalities with dropout OFF at inference. Native protocol, paired targets (pairing hidden), the harness
CLIP teachers of clip_teacher_nat<ID>, scored on the Fig. 2a evaluation nuclei with the shared evaluator.
Leaves: $OUTPATH/student_regime/<method>_<config>/<target>/<source|all>/<rep>
  latents_target_eval.npz          dropout off (primary)        -> scored as <method>_<config>
  latents_target_eval_dropout.npz  dropout on (same model)      -> copied to <method>_<config>__drop/... and scored
Resumable (trained leaves and scored leaves are skipped); GPU slots run one student each; scoring runs on CPU in parallel.
Cooperative: a leaf is claimed by creating its log_run.txt exclusively, and leaves already claimed by another instance are skipped,
so several instances can share a queue (--reverse walks the configs from the end, for a helper instance).
  python regime_sweep.py --configs base lam0 ... --methods kdclip --reps 0 --gpus 1 2 3 4 5 7 8 9
"""
import itertools
import os
import sys
import time
import shutil
import subprocess
from argparse import ArgumentParser
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
ID = '08111004'
DATASETS = ['DLPFC_Anderson', 'Midbrain_Adams', 'DLPFC_Ma', 'PFC_Zhu']
PY = os.path.expanduser('~/.conda/envs/eclare_env/bin/python')

## config name -> extra student_native.py arguments (all others: published regime)
CONFIGS = {
    'base': [],
    'lam0': ['--distil_lambda', '0'], 'lam0.25': ['--distil_lambda', '0.25'], 'lam0.5': ['--distil_lambda', '0.5'],
    'lam0.75': ['--distil_lambda', '0.75'], 'lam0.9': ['--distil_lambda', '0.9'], 'lam1': ['--distil_lambda', '1'],
    'tdrop': ['--teacher_dropout'],
    'p0': ['--dropout_p', '0'], 'p0.1': ['--dropout_p', '0.1'],
    ## latent collapse fixes (2026-11-13): linear final encoder layer (no ReLU before L2); small training dropout with eval inference
    'lin': ['--final_activation', 'none'], 'p0.05': ['--dropout_p', '0.05'], 'p0.2': ['--dropout_p', '0.2'],
    ## Table 1 grid (R1.9 / R3.4: selection on paired targets, no MDD, no labels needed for 1-FOSCTTM / iLISI)
    'p0.5': ['--dropout_p', '0.5'], 'p0.7': ['--dropout_p', '0.7'], 'p0.9': ['--dropout_p', '0.9'],
    'u128': ['--num_units', '128'], 'u512': ['--num_units', '512'], 'l1': ['--num_layers', '1'], 'l3': ['--num_layers', '3'],
    'T0.5': ['--temperature', '0.5'], 'T0.33': ['--temperature', '0.33'], 'T0.25': ['--temperature', '0.25'], 'T0.2': ['--temperature', '0.2'],
    'T2': ['--temperature', '2'],
    'learnT': ['--learn_temperature'],
    'intra': ['--intra_negatives'],
    'jointkd': ['--joint_kd'],
    'ep30': ['--epochs', '30'], 'ep100': ['--epochs', '100'], 'val': ['--val_every', '1', '--save_epochs', '5', '10', '15', '20', '30', '50', '100'],  # student training length (2026-11-29 epoch gate)
    'clean': ['--mmd_clean'],
    'wide': ['--mmd_sigmas', '0.05', '0.1', '0.2', '0.35', '0.5'],
    'mid': ['--mmd_sigmas', '0.02', '0.05', '0.1', '0.2', '0.35'],
    'xwide': ['--mmd_sigmas', '0.1', '0.2', '0.5', '1', '2'],  # dense (linear-head) latents: unit vectors ~1.4 apart
    'mmd0': ['--mmd_weight', '0'], 'mmd1': ['--mmd_weight', '1'],  # MMD weight tuning (2026-11-26)
    'mmd3': ['--mmd_weight', '3'], 'mmd10': ['--mmd_weight', '10'], 'mmd30': ['--mmd_weight', '30'], 'mmd100': ['--mmd_weight', '100'],
    ## teacher-ensemble options (2026-11-11: SCENA-style ensembling of the teachers; Themes A, C, G)
    'otsoft': ['--ot_ensemble', 'softmax'], 'otfused': ['--ot_ensemble', 'fused'], 'kdfused': ['--kd_ensemble', 'fused'],
    'wuni': ['--teacher_weights', 'uniform'], 'wloso': ['--teacher_weights', 'loso'],
    ## 2026-11-28: teacher weights = averaged per-dataset oracle stacks (avg_oracle_weights.py)
    'wavg': ['--teacher_weights', 'loso', '--weights_dir', os.path.join(OUTPATH, 'student_regime', 'ensemble_diag_avgoracle')], 'wtriad': ['--teacher_weights', 'triad'],
    'worc': ['--teacher_weights', 'oracle'], 'otpub': ['--ot_ensemble', 'published'], 'fraw': ['--fuse_raw'],
    ## composition mismatch (R2.1 / R3.3): microglia / immune nuclei absent from the target's ATAC training nuclei only
    'noMicATAC': ['--drop_train_celltypes', 'Microglia', 'Micro', 'immune', 'Micro P2RY12 APBB1IP', 'Micro P2RY12 GLDN', 'Micro P2RY12 CCL3',
                  'Macro F13A1 COLEC12', 'T SKAP1 CD247', '--drop_train_modality', 'atac'],
    ## source-only cell type (R2.1 / R3.3): microglia / immune nuclei absent from all the target's training nuclei (both modalities), while
    ## every teacher has seen them; scored on the shared types (celltype_withheld.py, microglia excluded from both modalities)
    'noMic': ['--drop_train_celltypes', 'Microglia', 'Micro', 'immune', 'Micro P2RY12 APBB1IP', 'Micro P2RY12 GLDN', 'Micro P2RY12 CCL3',
              'Macro F13A1 COLEC12', 'T SKAP1 CD247', '--drop_train_modality', 'both'],
    ## Theme H (R2.6): explicit batch correction on the student (batch key auto: donor; MDD sequencing batch; synthetic batch)
    'badv0.1': ['--batch_adv', '0.1'], 'badv0.3': ['--batch_adv', '0.3'], 'badv1': ['--batch_adv', '1'],
    'bmmd3': ['--batch_mmd', '3'], 'bmmd10': ['--batch_mmd', '10'], 'bmmd30': ['--batch_mmd', '30'],
    ## scaling sweep (R1.8 / R2.5 / R3.5): at most N target training nuclei per modality
    'n2500': ['--max_train_cells', '2500'], 'n5000': ['--max_train_cells', '5000'], 'n10000': ['--max_train_cells', '10000'],
    'n20000': ['--max_train_cells', '20000'],
}
## teacher sets of the multi-teacher variants (target -> [(leaf source directory, extra arguments)]):
##   eclare      the 3 other brain datasets (published ECLARE setting)
##   eclare2     every 2-teacher subset of them (R3.2: performance vs number / subset of teachers)
##   eclare3     every 3-teacher subset (MDD: R3.2 performance vs number of teachers up to 4)
##   eclareseed  3 seeds of one source as 3 teachers (R2.4: teacher multiplicity without data diversity)
##   eclaredeg   the 3 teachers with one of them replaced by a teacher trained on shuffled pairs (R3.1: noisy teacher data)
DEG_DIR = os.path.join(OUTPATH, f'clip_teacher_shuf{ID}')
NOMIC_DIR = os.path.join(OUTPATH, f'clip_teacher_nomic{ID}')  # teachers trained without microglia / immune nuclei
EP20_DIR = os.path.join(OUTPATH, f'clip_teacher_ep20{ID}')  # teachers trained for 20 epochs (early-stopped)
DEG_MODES = {'eclaredeg': 'shuf', 'eclarectswap': 'ctswap', 'eclarectswap2': 'ctswap2'}  # train_teacher_variants.py modes


def teacher_sets(method, target):
    others = [d for d in DATASETS if d != target]
    if method == 'kdclip':
        return [(s, ['--source', s]) for s in others]
    if method == 'eclare':
        return [('all', [])]
    if method == 'eclare2':
        return [(f'{a}+{b}', ['--teachers', a, b]) for i, a in enumerate(others) for b in others[i + 1:]]
    if method == 'eclare3':  # every 3-teacher subset (MDD has 4 teachers; on a paired target this equals 'eclare')
        return [('+'.join(c), ['--teachers', *c]) for c in itertools.combinations(others, 3)]
    if method == 'eclarescale':  # scaling sweep: the first k reference datasets as teachers, k = 1 .. all (leaf source k<k>)
        return [(f'k{k}', ['--teachers'] + others[:k]) for k in range(1, len(others) + 1)]
    if method == 'eclareseed':
        return [(s, ['--teachers', f'{s}:0', f'{s}:1', f'{s}:2']) for s in others]
    if method in DEG_MODES:  # one teacher replaced by its degraded variant (eclaredeg: shuffled pairs; eclarectswap*: confidently wrong)
        mode = DEG_MODES[method]; d = os.path.join(OUTPATH, f'clip_teacher_{mode}{ID}')
        return [(f'deg_{s}', ['--teacher_dirs', f'{s}={d}', '--weights_tag', f'_deg_{s}',
                              '--weights_dir', os.path.join(OUTPATH, 'student_regime', f'ensemble_diag_{mode}')]) for s in others]
    if method == 'eclarenomic':  # no teacher has seen microglia (target-only cell type)
        return [('all', ['--teacher_dirs'] + [f'{s}={NOMIC_DIR}' for s in others])]
    if method == 'eclarenomic1':  # one of the three teachers has not seen microglia
        return [(f'nomic_{s}', ['--teacher_dirs', f'{s}={NOMIC_DIR}']) for s in others]
    if method == 'eclareep20':
        return [('all', ['--teacher_dirs'] + [f'{s}={EP20_DIR}' for s in others])]
    if method == 'kdclipep20':
        return [(s, ['--source', s, '--teacher_dirs', f'{s}={EP20_DIR}']) for s in others]
    if method == 'kdclipnomic':
        return [(s, ['--source', s, '--teacher_dirs', f'{s}={NOMIC_DIR}']) for s in others]
    raise ValueError(method)
COMMON = ['--monitor', '--save_dropout_latents']


def log(msg, fh):
    line = f'{datetime.now():%Y-%m-%d %H:%M:%S} {msg}'
    print(line, flush=True); fh.write(line + '\n'); fh.flush()


def parse_config(name):
    """known config, or '+'-joined combination of known configs (e.g. intra+T0.25)"""
    args = []
    for part in name.split('+'):
        args += CONFIGS[part]
    return args


def main():
    p = ArgumentParser()
    p.add_argument('--configs', nargs='+', required=True)
    p.add_argument('--methods', nargs='+', default=['kdclip'], choices=['kdclip', 'eclare', 'eclare2', 'eclare3', 'eclarescale', 'eclareseed', 'eclaredeg', 'eclarectswap', 'eclarectswap2', 'eclarenomic', 'eclarenomic1', 'kdclipnomic', 'eclareep20', 'kdclipep20'])
    p.add_argument('--targets', nargs='+', default=DATASETS)
    p.add_argument('--reps', nargs='+', type=int, default=[0])
    p.add_argument('--gpus', nargs='+', default=['1', '2', '3', '4', '5', '7', '8', '9'])
    p.add_argument('--max_cpu', type=int, default=10)
    p.add_argument('--root', default=os.path.join(OUTPATH, 'student_regime'))
    p.add_argument('--skip_drop_score', action='store_true', help='do not score the dropout-on sibling (__drop); the latents are kept')
    p.add_argument('--reverse', action='store_true', help='process the configs from the last one (helper instance)')
    p.add_argument('--exclude_teachers', nargs='+', default=[], help='skip teacher sets (eclare2/eclare3 subsets) that contain any of these datasets (e.g. Midbrain_Adams)')
    a = p.parse_args()
    os.makedirs(a.root, exist_ok=True)
    fh = open(os.path.join(a.root, 'sweep.log'), 'a')
    env = dict(os.environ, OUTPATH=OUTPATH, PYTHONNOUSERSITE='1', OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               CUDA_DEVICE_ORDER='PCI_BUS_ID')
    env.setdefault('ZS_INPUTS', os.path.join(OUTPATH, 'zeroshot_inputs')); env.setdefault('DATAPATH', '/home/mcb/users/dmannk/scMultiCLIP/data')
    teacher_dir = os.path.join(OUTPATH, f'clip_teacher_nat{ID}')

    train_q, score_q = [], []
    for c in (a.configs[::-1] if a.reverse else a.configs):
        extra = parse_config(c)
        for m in a.methods:
            for t in a.targets:
                for s, targs in teacher_sets(m, t):
                    if any(x in s.split('+') for x in a.exclude_teachers):
                        continue
                    for r in a.reps:
                        leaf = os.path.join(a.root, f'{m}_{c}', t, s, str(r))
                        cmd = [PY, os.path.join(HERE, 'student_native.py'), '--target', t, '--rep', str(r), '--teacher_dir', teacher_dir,
                               '--outdir', leaf] + targs + extra + COMMON
                        if os.path.exists(os.path.join(leaf, 'latents_target_eval.npz')):
                            score_q.append(leaf)
                        else:
                            train_q.append((leaf, cmd))
    log(f'sweep: {len(train_q)} to train, {len(score_q)} trained leaves to score; configs {a.configs}; gpus {a.gpus}', fh)

    def score_jobs(leaf):
        """(leaf to score, method name) for the dropout-off leaf and its dropout-on sibling"""
        rel = os.path.relpath(leaf, a.root); name = rel.split(os.sep)[0]
        jobs = [(leaf, name)]
        drop = os.path.join(leaf, 'latents_target_eval_dropout.npz')
        if os.path.exists(drop) and not a.skip_drop_score:
            sib = os.path.join(a.root, name + '__drop', *rel.split(os.sep)[1:])
            os.makedirs(sib, exist_ok=True)
            if not os.path.exists(os.path.join(sib, 'latents_target_eval.npz')):
                shutil.copy(drop, os.path.join(sib, 'latents_target_eval.npz'))
            jobs.append((sib, name + '__drop'))
        return [j for j in jobs if not os.path.exists(os.path.join(j[0], 'done'))]

    pending_scores = [j for leaf in score_q for j in score_jobs(leaf)]
    running_train, running_score = {}, {}  # gpu -> (proc, leaf); proc -> leaf
    free = list(a.gpus)
    n_fail = 0
    while train_q or running_train or pending_scores or running_score:
        ## finished trainings
        for g, (proc, leaf, t0) in list(running_train.items()):
            if proc.poll() is not None:
                del running_train[g]; free.append(g)
                if proc.returncode == 0 and os.path.exists(os.path.join(leaf, 'latents_target_eval.npz')):
                    log(f'trained {os.path.relpath(leaf, a.root)} ({(time.time() - t0) / 60:.1f} min, gpu {g})', fh)
                    pending_scores += score_jobs(leaf)
                else:
                    n_fail += 1; log(f'FAILED training {os.path.relpath(leaf, a.root)} (exit {proc.returncode}); see {leaf}/log_run.txt', fh)
        for proc, (leaf, name) in list(running_score.items()):
            if proc.poll() is not None:
                del running_score[proc]
                if proc.returncode != 0:
                    n_fail += 1; log(f'FAILED scoring {os.path.relpath(leaf, a.root)}; see {leaf}/log_eval.txt', fh)
        ## launch
        while train_q and free:
            leaf, cmd = train_q.pop(0)
            if os.path.exists(os.path.join(leaf, 'latents_target_eval.npz')):  # trained meanwhile by another instance
                pending_scores += score_jobs(leaf); continue
            os.makedirs(leaf, exist_ok=True)
            try:  # claim: exclusive creation of the run log (skipped if another instance has started this leaf)
                fd = os.open(os.path.join(leaf, 'log_run.txt'), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                log(f'skipped {os.path.relpath(leaf, a.root)} (claimed by another instance)', fh); continue
            g = free.pop(0)
            proc = subprocess.Popen(cmd, stdout=os.fdopen(fd, 'w'), stderr=subprocess.STDOUT, env=dict(env, CUDA_VISIBLE_DEVICES=g))
            running_train[g] = (proc, leaf, time.time())
        while pending_scores and len(running_score) < a.max_cpu:
            leaf, name = pending_scores.pop(0)
            proc = subprocess.Popen([PY, os.path.join(BENCH, 'evaluate_latents.py'), '--leaf', leaf, '--method', name, '--native'],
                                    stdout=open(os.path.join(leaf, 'log_eval.txt'), 'w'), stderr=subprocess.STDOUT,
                                    env=dict(env, CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2'))
            running_score[proc] = (leaf, name)
        time.sleep(10)
    log(f'sweep finished ({n_fail} failures)', fh)


if __name__ == '__main__':
    main()
