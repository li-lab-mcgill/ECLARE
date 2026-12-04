"""
Driver of the native-protocol benchmarks (R1.1, R1.2), run by tmux_native_benchmark.sh in a detached tmux session; same mechanics as
zeroshot_driver.py (offline, resumable, idempotent; jobs in their own session, adopted after a driver restart via running.pid).
  native_paired (Exp 1): each method trained on a paired target with pairing hidden, scored on the 5000 Fig. 2a evaluation nuclei
  native_mdd    (Exp 2): each method trained on unpaired MDD, scored on 5000 + 5000 nuclei of the published students' validation set
Leaves: <OUTPATH>/<method>_nat<ID>/<target>/<none|ref|all|source>/<rep>. Order: smoke leaves of every (method, benchmark) first, then the
Exp 1 grid, then the Exp 2 grid (chained, no idle resources between them). A (method, benchmark) grid starts once its smoke leaf passes
the gate: finite metrics and, for paired targets, target 1-FOSCTTM >= --gate. KD-CLIP / ECLARE students wait for their CLIP teachers.
Control files in <OUTPATH>/native_benchmark_<ID>/: retry_<method> re-tests held methods, force_<method> runs their grids regardless.
Progress: status.md, gate.tsv; logs in each leaf (log_run.txt, log_eval.txt, time_run.txt).
"""
import os
import sys
import time
import json
import math
import shutil
import subprocess
from argparse import ArgumentParser
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from io_utils import DATASETS, REPLICATE_SEEDS, OUTPATH, DATAPATH, INPUTS_DIR, reference_datasets

ENVS = os.path.expanduser('~/.conda/envs')
SETUP_DIR = os.path.join(OUTPATH, 'zeroshot_setup')
TARGETS = {'native_paired': DATASETS, 'native_mdd': ['MDD']}
SMOKE = {'native_paired': ('DLPFC_Anderson', 'DLPFC_Ma', 0), 'native_mdd': ('MDD', 'DLPFC_Anderson', 0)}  # (target, source for per-source methods, rep)
## name: env, resource, runner, kind (source level of the leaf), benchmarks, extra runner args, evaluation ('native' | 'zeroshot'), setup marker
METHODS = {
    'clip_teacher':  ('eclare_env',  'gpu', 'clip/clip_zs.py',                     'source', ['native_paired'], ['--save_teacher'], 'zeroshot', None),
    'kdclip':        ('eclare_env',  'gpu', 'students/student_native.py',          'source', ['native_paired'], ['TEACHERS', '--inference_dropout'], 'native', None),
    'eclare':        ('eclare_env',  'gpu', 'students/student_native.py',          'all',    ['native_paired'], ['TEACHERS', '--inference_dropout'], 'native', None),
    'glue':          ('glue_env',    'gpu', 'glue/glue_native.py',                 'none',   ['native_paired', 'native_mdd'], [], 'native', None),
    'scdart':        ('scdart_env',  'gpu', 'scdart/scdart_native.py',             'none',   ['native_paired', 'native_mdd'], [], 'native', None),
    'scjoint':       ('scjoint_env', 'gpu', 'scjoint/scjoint_native.py',           'none',   ['native_paired', 'native_mdd'], [], 'native', None),
    'sccross':       ('sccross_env', 'gpu', 'sccross/sccross_native.py',           'none',   ['native_paired', 'native_mdd'], [], 'native', 'sccross_env.done'),
    'multivi':       ('scvi_env',    'gpu', 'multivi/multivi_native.py',           'ref',    ['native_paired', 'native_mdd'], [], 'native', None),
    'cobolt':        ('cobolt_env',  'gpu', 'cobolt/cobolt_native.py',             'ref',    ['native_paired', 'native_mdd'], [], 'native', 'cobolt_env.done'),
    'seurat_bridge': ('eclare_env',  'cpu', 'seurat_bridge/seurat_bridge_native.py', 'ref',  ['native_paired', 'native_mdd'], [], 'native', 'seurat5_env.done'),
    'clip':          ('eclare_env',  'gpu', 'clip/clip_zs.py',                     'source', ['native_mdd'], [], 'native', None),  # CLIP zero-shot on MDD (harness)
    'pub_eclare':    ('eclare_env',  'cpu', 'mdd/reembed_published_mdd.py',        'all',    ['native_mdd'], ['--model', 'eclare', '--inference_dropout'], 'native', None),
    'pub_kdclip':    ('eclare_env',  'cpu', 'mdd/reembed_published_mdd.py',        'source', ['native_mdd'], ['--model', 'kdclip', '--inference_dropout'], 'native', None),
    'pub_clip':      ('eclare_env',  'cpu', 'mdd/reembed_published_mdd.py',        'source', ['native_mdd'], ['--model', 'clip'], 'native', None),
    ## Theme H (2026-11-12): methods with their own batch correction (batch key auto: synthetic batch; MDD sequencing batch; else donor)
    'glue_batch':    ('glue_env',    'gpu', 'glue/glue_native.py',                 'none',   ['native_paired', 'native_mdd'], ['--batch_key', 'auto'], 'native', None),
    'multivi_batch': ('scvi_env',    'gpu', 'multivi/multivi_native.py',           'ref',    ['native_paired', 'native_mdd'], ['--batch_key', 'auto'], 'native', None),
    'harmony_ga':    ('eclare_env',  'cpu', 'batch/harmony_ga.py',                 'none',   ['native_paired', 'native_mdd'], [], 'native', None),
    'harmony_ga_mod': ('eclare_env', 'cpu', 'batch/harmony_ga.py',                 'none',   ['native_paired', 'native_mdd'], ['--no_batch'], 'native', None),
    ## zero-shot CLIP teachers of clip_teacher_nat08111004 re-embedding modified (synthetic-batch) targets
    'clip_reembed':  ('eclare_env',  'gpu', 'batch/clip_reembed.py',               'source', ['native_paired'], [], 'native', None),
    ## CLIP teachers trained with a donor adversary on the source nuclei (gradient reversal, weight 1); zero-shot on the target
    'clip_badv':     ('eclare_env',  'gpu', 'clip/clip_zs.py',                     'source', ['native_paired', 'native_mdd'], ['--batch_adv', '1'], 'zeroshot', None),
}

parser = ArgumentParser()
parser.add_argument('--id', default=None, help='benchmark ID (default: resume the current one, or start a new one)')
parser.add_argument('--benchmarks', default='native_paired,native_mdd')
parser.add_argument('--gpus', default='1,2,3,4,5,7,8,9', help="GPU job slots; 'g_k' = an extra slot on GPU g (small jobs; see --busy_mb)")
parser.add_argument('--methods', default='all')
parser.add_argument('--cpu_slots', type=int, default=4)
parser.add_argument('--eval_slots', type=int, default=6)
parser.add_argument('--min_free_gb', type=float, default=60)
parser.add_argument('--min_disk_gb', type=float, default=30)
parser.add_argument('--start_spacing', type=float, default=60)
parser.add_argument('--gate', type=float, default=0.55, help='minimum target 1-FOSCTTM of a paired-target smoke leaf to run the grid')
parser.add_argument('--force', default='')
parser.add_argument('--smoke_only', action='store_true')
parser.add_argument('--max_attempts', type=int, default=2)
parser.add_argument('--targets', default='', help='comma-separated subset of targets (default: all of the benchmarks)')
parser.add_argument('--reps', default='', help='comma-separated subset of replicates (default: all)')
parser.add_argument('--reps_for', default='', help="per-method replicate subsets, e.g. 'multivi_batch=0;glue=0:1' (overrides --reps)")
parser.add_argument('--busy_mb', type=int, default=1500, help='a GPU with more memory in use (by other processes) is skipped; GPUs have 11 GB and '
                    'native jobs use <= 4.3 GB, so a higher value lets a job share a GPU with a small external job (e.g. the scCross Fig. 2a grid)')
args = parser.parse_args()

current = os.path.join(OUTPATH, 'native_benchmark_current.txt')
if args.id is None:
    args.id = open(current).read().strip() if os.path.exists(current) else datetime.now().strftime('%d%H%M%S')
with open(current, 'w') as f:
    f.write(args.id)
BENCH = os.path.join(OUTPATH, f'native_benchmark_{args.id}')
os.makedirs(BENCH, exist_ok=True)
benchmarks = args.benchmarks.split(',')
methods = [m for m in (list(METHODS) if args.methods == 'all' else args.methods.split(',')) if set(METHODS[m][4]) & set(benchmarks)]
forced = set(m for m in args.force.split(',') if m)
gpus = [g for g in args.gpus.split(',') if g != '']
method_dir = lambda m: os.path.join(OUTPATH, f'{m}_nat{args.id}')
leaf_of = lambda m, t, s, r: os.path.join(method_dir(m), t, s, str(r))
base_env = dict(os.environ, OUTPATH=OUTPATH, DATAPATH=DATAPATH, ZS_INPUTS=INPUTS_DIR, ECLARE_ROOT=os.path.dirname(os.path.dirname(HERE)),
                OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', NUMBA_NUM_THREADS='4', PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1', CUDA_DEVICE_ORDER='PCI_BUS_ID',
                MKL_THREADING_LAYER='GNU')


def log(msg):
    print(f'{datetime.now():%F %T} {msg}', flush=True)


def py(env):
    return os.path.join(ENVS, env, 'bin', 'python')


def env_ready(m):
    env, marker = METHODS[m][0], METHODS[m][7]
    return os.path.exists(py(env)) and (marker is None or os.path.exists(os.path.join(SETUP_DIR, marker)))


def mem_available_gb():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable'):
            return int(line.split()[1]) / 1e6
    return 0


def disk_free_gb():
    return shutil.disk_usage(OUTPATH).free / 1e9


def gpu_busy(g):
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits', '-i', g.split('_')[0]], capture_output=True, text=True, timeout=30)
        return int(out.stdout.strip()) > args.busy_mb
    except Exception:
        return False


def has_latents(leaf):
    return os.path.exists(os.path.join(leaf, 'latents_target_eval.npz'))


def is_done(leaf):
    return os.path.exists(os.path.join(leaf, 'done'))


def running_pid(leaf):
    path = os.path.join(leaf, 'running.pid')
    if not os.path.exists(path):
        return None
    try:
        pid = int(open(path).read().split()[0])
        os.kill(pid, 0)
        return pid
    except (ValueError, ProcessLookupError, PermissionError, IndexError):
        os.remove(path)
        return None


def bench_of(target):
    return 'native_mdd' if target == 'MDD' else 'native_paired'


def sources_of(m, target):
    kind = METHODS[m][3]
    return reference_datasets(target) if kind == 'source' else [kind]


def leaves(m):
    """(target, source, rep) of a method, smoke leaves first"""
    out = []
    for b in benchmarks:
        if b not in METHODS[m][4]:
            continue
        for t in TARGETS[b]:
            if args.targets and t not in args.targets.split(','):
                continue
            for s in sources_of(m, t):
                for r in REPLICATE_SEEDS:
                    rf = dict(x.split('=') for x in args.reps_for.split(';') if x)
                    if m in rf:
                        if str(r) not in rf[m].split(':'):
                            continue
                    elif args.reps and str(r) not in args.reps.split(','):
                        continue
                    out.append((t, s, r))
    return sorted(out, key=lambda x: (not is_smoke(m, *x), x[0] == 'MDD', x[2], x[0], x[1]))


def is_smoke(m, t, s, r):
    st, ss, sr = SMOKE[bench_of(t)]
    ## teachers: all of the smoke target and replicate (the ECLARE smoke leaf needs every one of them)
    return t == st and r == sr and (s == ss if METHODS[m][3] == 'source' and m != 'clip_teacher' else True)


def deps(m, t, s, r):
    """leaves that must be done before this one (students: their CLIP teachers)"""
    if m == 'kdclip':  # students embed with dropout active (--inference_dropout, user decision 2026-11-08)
        return [leaf_of('clip_teacher', t, s, r)]
    if m == 'eclare':
        return [leaf_of('clip_teacher', t, x, r) for x in reference_datasets(t)]
    return []


def run_sync(cmd, logfile, env=None):
    with open(logfile, 'a') as f:
        f.write(f'\n### {datetime.now():%F %T} {" ".join(cmd)}\n'); f.flush()
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env or base_env).returncode


class Job:
    def __init__(self, method, target, source, rep, phase):
        self.method, self.target, self.source, self.rep, self.phase = method, target, source, rep, phase
        self.leaf = leaf_of(method, target, source, rep)
        self.resource = 'eval' if phase == 'eval' else METHODS[method][1]
        self.attempts, self.proc, self.gpu, self.t0, self.tried_gpus = 0, None, None, None, []

    @property
    def name(self):
        return f'{self.phase}:{self.method}:{self.target}/{self.source}:{self.rep}'

    @property
    def key(self):
        return (self.method, self.target, self.source, self.rep)

    def command(self):
        env, _, runner, kind, _, extra, evaluation, _ = METHODS[self.method]
        if self.phase == 'eval':
            cmd = [py('eclare_env'), os.path.join(HERE, 'evaluate_latents.py'), '--leaf', self.leaf, '--method', self.method, '--inputs_dir', INPUTS_DIR]
            return cmd + (['--native'] if evaluation == 'native' or self.target == 'MDD' else [])  # MDD (unpaired): native evaluation only
        extra = [x if x != 'TEACHERS' else '--teacher_dir' for x in extra]
        if '--teacher_dir' in extra:
            extra.insert(extra.index('--teacher_dir') + 1, method_dir('clip_teacher'))
        common = ['--target', self.target, '--rep', str(self.rep), '--outdir', self.leaf, '--inputs_dir', INPUTS_DIR]
        if kind == 'source':
            common += ['--source', self.source]
        return ['/usr/bin/time', '-v', '-o', os.path.join(self.leaf, 'time_run.txt'), py(env), os.path.join(HERE, runner)] + common + extra

    def start(self, gpu=None):
        os.makedirs(self.leaf, exist_ok=True)
        env = dict(base_env, CUDA_VISIBLE_DEVICES=gpu.split('_')[0] if gpu is not None else '')  # slot '6_2' = second job slot on GPU 6
        if self.phase == 'eval':
            env['JAX_PLATFORMS'] = 'cpu'
        self.gpu, self.t0 = gpu, time.time()
        self.attempts += 1
        self.logf = open(os.path.join(self.leaf, f'log_{self.phase}.txt'), 'a')
        self.logf.write(f'\n### attempt {self.attempts} {datetime.now():%F %T} gpu={gpu}\n'); self.logf.flush()
        self.proc = subprocess.Popen(self.command(), stdout=self.logf, stderr=subprocess.STDOUT, env=env, cwd=self.leaf, start_new_session=True)
        with open(os.path.join(self.leaf, 'running.pid'), 'w') as f:
            f.write(f'{self.proc.pid} {self.phase} gpu={gpu}\n')

    def finish(self):
        self.logf.close()
        try:
            os.remove(os.path.join(self.leaf, 'running.pid'))
        except FileNotFoundError:
            pass

    def succeeded(self):
        if self.proc.returncode != 0:
            return False
        if self.phase == 'eval':
            return is_done(self.leaf)
        return has_latents(self.leaf) and (self.method != 'clip_teacher' or os.path.exists(os.path.join(self.leaf, 'teacher.pt')))


## ------------------------------------------------------------------ evaluator self-test (shared with the zero-shot benchmark)
selftest = os.path.join(BENCH, 'selftest.json')
if not (os.path.exists(selftest) and json.load(open(selftest)).get('passed')):
    if run_sync([py('eclare_env'), os.path.join(HERE, 'selftest_evaluator.py'), '--outdir', BENCH], os.path.join(BENCH, 'log_selftest.txt'), env=dict(base_env, JAX_PLATFORMS='cpu')) != 0:
        sys.exit('evaluator self-test failed, see selftest.json / log_selftest.txt')
log(f'native benchmarks {args.id} ({benchmarks}): methods {methods}, GPUs {gpus}, outputs {BENCH}')

## ------------------------------------------------------------------ gate per (method, benchmark)
gate_path = os.path.join(BENCH, 'gate.tsv')
gate = {}
if os.path.exists(gate_path):
    for line in open(gate_path).read().splitlines()[1:]:
        m, b, decision, value, reason = line.split('\t')
        if decision == 'pass':
            gate[(m, b)] = (decision, value, reason)


def write_gate():
    with open(gate_path, 'w') as f:
        f.write('method\tbenchmark\tdecision\ttarget_1-foscttm\treason\n')
        for (m, b), (d, v, r) in sorted(gate.items()):
            f.write(f'{m}\t{b}\t{d}\t{v}\t{r}\n')


def smoke_leaf(m, b):
    t, s, r = SMOKE[b]
    return leaf_of(m, t, s if METHODS[m][3] == 'source' else METHODS[m][3], r)


def decide_gate(m, b):
    try:
        tgt = json.load(open(os.path.join(smoke_leaf(m, b), 'metrics_summary.json')))['target']
        vals = [tgt[k] for k in ['ilisis', 'nmi', 'ari', 'clisis']]
        finite = all(v is not None and math.isfinite(v) for v in vals)
        fos = 1 - tgt['foscttm_score'] if b == 'native_paired' else float('nan')
    except Exception as e:
        gate[(m, b)] = ('hold', 'nan', f'no smoke-test metrics ({type(e).__name__})'); write_gate(); return
    ok = finite and (b != 'native_paired' or fos >= args.gate)
    reason = 'ok' if ok else ('non-finite metrics' if not finite else f'target 1-FOSCTTM < {args.gate}')
    if not ok and m in forced:
        ok, reason = True, f'forced ({reason})'
    gate[(m, b)] = ('pass' if ok else 'hold', f'{fos:.3f}', reason)
    write_gate()
    log(f'gate {m} {b}: {gate[(m, b)]}')


def passed(m, b):
    return gate.get((m, b), ('',))[0] == 'pass'


pending, running, failed = [], [], []
external = []
enqueued = set()
deferred = [m for m in methods if not env_ready(m)]


def enqueue(m):
    """queue the smoke leaves of every benchmark of m, and the grid of benchmarks whose gate passed"""
    for (t, s, r) in leaves(m):
        b = bench_of(t)
        if not (is_smoke(m, t, s, r) or (passed(m, b) and not args.smoke_only)):
            continue
        if (m, t, s, r) in enqueued:
            continue
        leaf = leaf_of(m, t, s, r)
        enqueued.add((m, t, s, r))
        if is_done(leaf):
            if is_smoke(m, t, s, r) and (m, b) not in gate:
                decide_gate(m, b)
                if passed(m, b):
                    enqueue(m)
            continue
        job = Job(m, t, s, r, 'eval' if has_latents(leaf) else 'run')
        pid = running_pid(leaf)
        if pid is not None:
            external.append((job, pid)); log(f'adopting running job {job.name} (pid {pid})')
        else:
            pending.append(job)


for m in methods:
    if m not in deferred:
        enqueue(m)
log(f'deferred until their environment is ready: {deferred}' if deferred else 'all environments ready')


def priority(j):
    smoke = is_smoke(j.method, j.target, j.source, j.rep)
    return (0 if j.phase == 'eval' else 1, 0 if smoke else 1, 0 if j.method == 'clip_teacher' else 1, j.target == 'MDD', j.rep, j.target, j.source, j.method)


def count_done(m):
    return sum(is_done(leaf_of(m, t, s, r)) for (t, s, r) in leaves(m))


last_start, last_status = 0, 0


def write_status():
    lines = [f'# Native-protocol benchmarks {args.id}', f'updated {datetime.now():%F %T}  |  RAM available {mem_available_gb():.0f} GB  |  disk free {disk_free_gb():.0f} GB', '',
             '| method | done | running | pending | failed | gate (paired) | gate (MDD) |', '|---|---|---|---|---|---|---|']
    for m in methods:
        g = lambda b: ('-' if b not in METHODS[m][4] or b not in benchmarks else
                       ('deferred (env)' if m in deferred else (f'{gate[(m, b)][0]} ({gate[(m, b)][1]})' if (m, b) in gate else 'smoke test')))
        lines.append(f"| {m} | {count_done(m)}/{len(leaves(m))} | {sum(j.method == m for j in running) + sum(j.method == m for j, _ in external)} | "
                     f"{sum(j.method == m for j in pending)} | {sum(j.method == m for j in failed)} | {g('native_paired')} | {g('native_mdd')} |")
    lines += ['', '## running'] + [f'- {j.name} gpu={j.gpu} {int((time.time() - j.t0) / 60)} min' for j in running]
    lines += [f'- {j.name} (adopted, pid {pid})' for j, pid in external]
    lines += ['', '## failed (after retries)'] + [f'- {j.name}: {j.leaf}/log_{j.phase}.txt' for j in failed]
    with open(os.path.join(BENCH, 'status.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


def after_done(j):
    log(f'done {j.name}')
    b = bench_of(j.target)
    if is_smoke(j.method, j.target, j.source, j.rep) and (j.method, b) not in gate:
        decide_gate(j.method, b)
        if passed(j.method, b):
            enqueue(j.method)


while pending or running or deferred or external:
    for (job, pid) in list(external):
        try:
            os.kill(pid, 0); continue
        except ProcessLookupError:
            pass
        external.remove((job, pid))
        try:
            os.remove(os.path.join(job.leaf, 'running.pid'))
        except FileNotFoundError:
            pass
        if is_done(job.leaf):
            after_done(job)
        else:
            pending.append(Job(job.method, job.target, job.source, job.rep, 'eval' if has_latents(job.leaf) else 'run'))
            log(f'adopted job {job.name} ended; queued {pending[-1].name}')

    for m in methods:
        for kind in ['retry', 'force']:
            ctrl = os.path.join(BENCH, f'{kind}_{m}')
            if not os.path.exists(ctrl):
                continue
            os.remove(ctrl)
            for b in METHODS[m][4]:
                if kind == 'force':
                    forced.add(m)
                    if (m, b) in gate and not passed(m, b):
                        gate[(m, b)] = ('pass', gate[(m, b)][1], f'forced by {ctrl}')
                elif not passed(m, b):
                    gate.pop((m, b), None)
                    sl = smoke_leaf(m, b)
                    for f in ['done', 'latents_target_eval.npz', 'latents_source_heldout.npz']:
                        if os.path.exists(os.path.join(sl, f)):
                            os.remove(os.path.join(sl, f))
            write_gate()
            for j in [j for j in failed if j.method == m]:
                failed.remove(j)
            for k in [k for k in enqueued if k[0] == m]:
                enqueued.discard(k)
            pending[:] = [j for j in pending if j.method != m]
            enqueue(m)
            log(f'{kind} requested for {m}')

    for m in list(deferred):
        if env_ready(m):
            deferred.remove(m); log(f'environment of {m} ready'); enqueue(m)

    for j in list(running):
        if j.proc.poll() is None:
            continue
        running.remove(j); j.finish()
        if j.succeeded():
            if j.phase == 'run':
                pending.append(Job(j.method, j.target, j.source, j.rep, 'eval'))
            else:
                after_done(j)
        elif j.attempts < args.max_attempts:
            log(f'failed {j.name} (attempt {j.attempts}), retrying'); j.tried_gpus.append(j.gpu); pending.insert(0, j)
        else:
            log(f'FAILED {j.name}, see {j.leaf}/log_{j.phase}.txt'); failed.append(j)
            b = bench_of(j.target)
            if is_smoke(j.method, j.target, j.source, j.rep) and (j.method, b) not in gate:
                gate[(j.method, b)] = ('hold', 'nan', f'smoke test {j.phase} failed'); write_gate()

    pending.sort(key=priority)
    can_start = time.time() - last_start >= args.start_spacing and mem_available_gb() >= args.min_free_gb and disk_free_gb() >= args.min_disk_gb
    for j in list(pending):
        if not can_start:
            break
        if j.phase == 'run' and not all(is_done(d) for d in deps(j.method, j.target, j.source, j.rep)):
            continue
        if j.resource in ('eval', 'cpu'):
            slots = args.eval_slots if j.resource == 'eval' else args.cpu_slots
            if sum(r.resource == j.resource for r in running) >= slots:
                continue
            gpu = None
        else:
            used = {r.gpu for r in running if r.resource == 'gpu'}
            free = [g for g in gpus if g not in used and not gpu_busy(g)]
            free = [g for g in free if g not in j.tried_gpus] or free
            if not free:
                continue
            gpu = free[0]
        pending.remove(j); j.start(gpu); running.append(j)
        log(f'start {j.name} gpu={gpu} (attempt {j.attempts})')
        if j.resource != 'eval':
            last_start = time.time()
            can_start = False
        else:
            can_start = mem_available_gb() >= args.min_free_gb

    ## students whose teachers failed can never start: report them instead of waiting forever
    blocked = [j for j in pending if j.phase == 'run' and any(f.leaf in deps(j.method, j.target, j.source, j.rep) for f in failed)]
    for j in blocked:
        pending.remove(j); failed.append(j); log(f'BLOCKED {j.name}: a teacher failed')

    if time.time() - last_status > 60:
        write_status(); last_status = time.time()
    time.sleep(10)

write_status()
log(f'all jobs finished ({len(failed)} failed); gate: {gate}')
for script in ['summarize_native.py', 'plot_native_benchmark.py']:
    if os.path.exists(os.path.join(HERE, script)):
        rc = run_sync([py('eclare_env'), os.path.join(HERE, script), '--id', args.id], os.path.join(BENCH, 'log_summary.txt'), env=dict(base_env, JAX_PLATFORMS='cpu'))
        log(f'{script}: exit code {rc}')
log('native benchmark driver finished')
