"""
Driver of the zero-shot benchmark (Fig. 2a; zero-shot benchmark), run by run_zeroshot_benchmark.sh in a detached tmux session.
Offline, resumable and idempotent: a leaf <OUTPATH>/<method>_zs<ID>/<target>/<source>/<rep> with a 'done' marker is never redone, and a leaf
with latents but no metrics is only evaluated. Stages:
  1. inputs (gene_coords.py, prepare_inputs.py), if missing
  2. evaluator self-test (selftest_evaluator.py); stops if it fails
  3. smoke test of each method on SMOKE_LEAF, then an automatic gate on held-out source 1-FOSCTTM (in-distribution sanity check)
  4. full grid (12 source -> target pairs x 3 replicates) for methods passing the gate; failed jobs are retried once (another GPU)
  5. summary and figures (summarize_benchmark.py, plot_zeroshot_benchmark.py)
Methods whose conda environment is not ready yet (Stage 0 still running) are deferred and picked up as soon as it is.
Progress: <OUTPATH>/zeroshot_benchmark_<ID>/status.md, gate.tsv, logs in each leaf (log_run.txt, log_eval.txt, time_run.txt).
"""
import os
import sys
import time
import json
import shutil
import subprocess
from argparse import ArgumentParser
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from io_utils import DATASETS, REPLICATE_SEEDS, SMOKE_LEAF, OUTPATH, DATAPATH, INPUTS_DIR, all_pairs, leaf_dir

ENVS = os.path.expanduser('~/.conda/envs')
SETUP_DIR = os.path.join(OUTPATH, 'zeroshot_setup')
METHODS = {  # name: (conda env, resource, runner, needs setup marker)
    'clip':          ('eclare_env',      'gpu', 'clip/clip_zs.py',                  None),   # trained in the harness (clip_reembed.py: published models, retired)
    'multivi':       ('scvi_env',        'gpu', 'multivi/multivi_zs.py',            None),
    'glue':          ('glue_env',        'gpu', 'glue/glue_zs.py',                  None),
    'scdart':        ('scdart_env',      'gpu', 'scdart/scdart_zs.py',              None),
    'scjoint':       ('scjoint_env',     'gpu', 'scjoint/scjoint_zs.py',            None),
    'seurat_bridge': ('seurat5_env',     'cpu', 'seurat_bridge/seurat_bridge_zs.R', 'seurat5_env.done'),
    'scbutterfly':   ('scbutterfly_env', 'gpu', 'scbutterfly/scbutterfly_zs.py',    'scbutterfly_env.done'),
    'sccross':       ('sccross_env',     'gpu', 'sccross/sccross_zs.py',            'sccross_env.done'),
    'mojitoo':       ('mojitoo_env',     'cpu', 'mojitoo/mojitoo_zs.py',            None),   # vertical method: Supplement only
}

parser = ArgumentParser()
parser.add_argument('--id', default=None, help='benchmark ID (default: resume the current one, or start a new one)')
parser.add_argument('--gpus', default='1,2,3,4,5,7')
parser.add_argument('--methods', default='all')
parser.add_argument('--cpu_slots', type=int, default=4, help='concurrent CPU method jobs (Seurat, MOJITOO, CLIP)')
parser.add_argument('--eval_slots', type=int, default=6, help='concurrent evaluation jobs')
parser.add_argument('--min_free_gb', type=float, default=60, help='available RAM required to start a job')
parser.add_argument('--min_disk_gb', type=float, default=30, help='free disk space required to start a job')
parser.add_argument('--start_spacing', type=float, default=60, help='seconds between job starts (data loading peaks at start)')
parser.add_argument('--gate', type=float, default=0.70, help='minimum held-out source 1-FOSCTTM of the smoke test to run the full grid')
parser.add_argument('--force', default='', help='comma-separated methods to run on the full grid even if they fail the gate')
parser.add_argument('--smoke_only', action='store_true')
parser.add_argument('--max_attempts', type=int, default=2)
parser.add_argument('--env_wait_hours', type=float, default=24, help='how long to wait for environments that are still being created')
parser.add_argument('--skip_inputs', action='store_true', help='do not (re)run prepare_inputs.py (e.g. while it runs elsewhere; smoke tests only need their pair)')
args = parser.parse_args()

## ------------------------------------------------------------------ benchmark ID and directories
current = os.path.join(OUTPATH, 'zeroshot_benchmark_current.txt')
if args.id is None:
    args.id = open(current).read().strip() if os.path.exists(current) else datetime.now().strftime('%d%H%M%S')
with open(current, 'w') as f:
    f.write(args.id)
BENCH = os.path.join(OUTPATH, f'zeroshot_benchmark_{args.id}')
os.makedirs(BENCH, exist_ok=True)
methods = list(METHODS) if args.methods == 'all' else args.methods.split(',')
forced = set(m for m in args.force.split(',') if m)
gpus = [g for g in args.gpus.split(',') if g != '']
method_dir = lambda m: os.path.join(OUTPATH, f'{m}_zs{args.id}')
base_env = dict(os.environ, OUTPATH=OUTPATH, DATAPATH=DATAPATH, ZS_INPUTS=INPUTS_DIR, ECLARE_ROOT=os.path.dirname(os.path.dirname(HERE)),
                OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', NUMBA_NUM_THREADS='4', PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1', CUDA_DEVICE_ORDER='PCI_BUS_ID')


def log(msg):
    print(f'{datetime.now():%F %T} {msg}', flush=True)


def py(env):
    return os.path.join(ENVS, env, 'bin', 'python')


def env_ready(m):
    env, _, runner, marker = METHODS[m]
    exe = os.path.join(ENVS, env, 'bin', 'Rscript' if runner.endswith('.R') else 'python')
    return os.path.exists(exe) and (marker is None or os.path.exists(os.path.join(SETUP_DIR, marker)))


def mem_available_gb():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable'):
            return int(line.split()[1]) / 1e6
    return 0


def disk_free_gb():
    return shutil.disk_usage(OUTPATH).free / 1e9


def gpu_busy(g):
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits', '-i', g], capture_output=True, text=True, timeout=30)
        return int(out.stdout.strip()) > 1500
    except Exception:
        return False


def has_latents(leaf):
    return all(os.path.exists(os.path.join(leaf, f'latents_{p}.npz')) or os.path.exists(os.path.join(leaf, f'latents_{p}.h5')) for p in ['target_eval', 'source_heldout'])


def running_pid(leaf):
    """PID of a job still running in this leaf (started by an earlier driver instance), else None"""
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


def features_ready(source, target):
    prefix = os.path.join(INPUTS_DIR, 'features', f'{source}__to__{target}')
    return os.path.exists(prefix + '.peaks.tsv') and os.path.exists(prefix + '.genes.txt') and all(
        os.path.exists(os.path.join(INPUTS_DIR, 'splits', f'{d}.csv')) for d in (source, target))


def run_sync(cmd, logfile, env=None):
    with open(logfile, 'a') as f:
        f.write(f'\n### {datetime.now():%F %T} {" ".join(cmd)}\n'); f.flush()
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env or base_env).returncode


## ------------------------------------------------------------------ jobs
class Job:
    def __init__(self, method, source, target, rep, phase):
        self.method, self.source, self.target, self.rep, self.phase = method, source, target, rep, phase
        self.leaf = leaf_dir(method_dir(method), source, target, rep)
        self.resource = 'eval' if phase == 'eval' else METHODS[method][1]
        self.attempts, self.proc, self.gpu, self.t0, self.tried_gpus = 0, None, None, None, []

    @property
    def name(self):
        return f'{self.phase}:{self.method}:{self.source}->{self.target}:{self.rep}'

    def command(self):
        common = ['--source', self.source, '--target', self.target, '--rep', str(self.rep), '--outdir', self.leaf, '--inputs_dir', INPUTS_DIR]
        if self.phase == 'eval':
            extra = []
            return [py('eclare_env'), os.path.join(HERE, 'evaluate_latents.py'), '--leaf', self.leaf, '--method', self.method, '--inputs_dir', INPUTS_DIR] + extra
        env, _, runner, _ = METHODS[self.method]
        exe = os.path.join(ENVS, env, 'bin', 'Rscript') if runner.endswith('.R') else py(env)
        return ['/usr/bin/time', '-v', '-o', os.path.join(self.leaf, 'time_run.txt'), exe, os.path.join(HERE, runner)] + common

    def start(self, gpu=None):
        os.makedirs(self.leaf, exist_ok=True)
        env = dict(base_env, CUDA_VISIBLE_DEVICES=gpu if gpu is not None else '')
        if self.phase == 'eval':
            env['JAX_PLATFORMS'] = 'cpu'
        self.gpu, self.t0 = gpu, time.time()
        self.attempts += 1
        logf = open(os.path.join(self.leaf, f'log_{self.phase}.txt'), 'a')
        logf.write(f'\n### attempt {self.attempts} {datetime.now():%F %T} gpu={gpu}\n'); logf.flush()
        ## own session: the job survives a restart of the driver or of its tmux session (running.pid lets the next driver adopt it)
        self.proc = subprocess.Popen(self.command(), stdout=logf, stderr=subprocess.STDOUT, env=env, cwd=self.leaf, start_new_session=True)
        with open(os.path.join(self.leaf, 'running.pid'), 'w') as f:
            f.write(f'{self.proc.pid} {self.phase} gpu={gpu}\n')
        self.logf = logf

    def finish(self):
        self.logf.close()
        try:
            os.remove(os.path.join(self.leaf, 'running.pid'))
        except FileNotFoundError:
            pass

    def succeeded(self):
        if self.proc.returncode != 0:
            return False
        return os.path.exists(os.path.join(self.leaf, 'done')) if self.phase == 'eval' else has_latents(self.leaf)


def leaves(method):
    out = [(s, t, r) for (s, t) in all_pairs() for r in REPLICATE_SEEDS]
    return [SMOKE_LEAF] + [x for x in out if x != SMOKE_LEAF]


## ------------------------------------------------------------------ stages 1-2: inputs and evaluator self-test
log(f'zero-shot benchmark {args.id}: methods {methods}, GPUs {gpus}, outputs {BENCH}')
if run_sync([py('eclare_env'), os.path.join(HERE, 'gene_coords.py')], os.path.join(BENCH, 'log_inputs.txt')) != 0:
    sys.exit('gene_coords.py failed, see log_inputs.txt')
if not args.skip_inputs and run_sync([py('eclare_env'), os.path.join(HERE, 'prepare_inputs.py'), '--inputs_dir', INPUTS_DIR], os.path.join(BENCH, 'log_inputs.txt')) != 0:
    sys.exit('prepare_inputs.py failed, see log_inputs.txt')
selftest = os.path.join(BENCH, 'selftest.json')
if not (os.path.exists(selftest) and json.load(open(selftest)).get('passed')):
    if run_sync([py('eclare_env'), os.path.join(HERE, 'selftest_evaluator.py'), '--outdir', BENCH], os.path.join(BENCH, 'log_selftest.txt'), env=dict(base_env, JAX_PLATFORMS='cpu')) != 0:
        sys.exit('evaluator self-test failed, see selftest.json / log_selftest.txt')
log('inputs ready, evaluator self-test passed')

## ------------------------------------------------------------------ stages 3-4: smoke tests, gate, grid
gate_path = os.path.join(BENCH, 'gate.tsv')
gate = {}
if os.path.exists(gate_path):
    for line in open(gate_path).read().splitlines()[1:]:
        m, decision, value, reason = line.split('\t')
        if decision == 'pass':  # holds are re-tried at each launch (e.g. after fixing a runner)
            gate[m] = (decision, value, reason)

def write_gate():
    with open(gate_path, 'w') as f:
        f.write('method\tdecision\tsource_1-foscttm\treason\n')
        for m, (d, v, r) in gate.items():
            f.write(f'{m}\t{d}\t{v}\t{r}\n')

def decide_gate(m):
    leaf = leaf_dir(method_dir(m), *SMOKE_LEAF)
    try:
        src = json.load(open(os.path.join(leaf, 'metrics_summary.json')))['source']
        value = 1 - src['foscttm_score']
    except Exception as e:
        gate[m] = ('hold', 'nan', f'no smoke-test metrics ({type(e).__name__})'); write_gate(); return
    ok = value >= args.gate
    gate[m] = ('pass' if ok or m in forced else 'hold', f'{value:.3f}', 'ok' if ok else (f'forced (< {args.gate})' if m in forced else f'held-out source 1-FOSCTTM < {args.gate}'))
    write_gate()
    log(f'gate {m}: {gate[m]}')

pending, running, failed, done_count = [], [], [], {m: 0 for m in methods}
external = []  # (job, pid): jobs started by an earlier driver instance and still running
deferred = [m for m in methods if not env_ready(m)]
enqueued = set()

def enqueue_method(m, smoke_only):
    for (s, t, r) in leaves(m):
        if smoke_only and (s, t, r) != SMOKE_LEAF:
            continue
        if (m, s, t, r) in enqueued:
            continue
        leaf = leaf_dir(method_dir(m), s, t, r)
        if os.path.exists(os.path.join(leaf, 'done')):
            done_count[m] += 1; enqueued.add((m, s, t, r)); continue
        pid = running_pid(leaf)
        job = Job(m, s, t, r, 'eval' if has_latents(leaf) else 'run')
        if pid is not None:
            external.append((job, pid)); log(f'adopting running job {job.name} (pid {pid})')
        else:
            pending.append(job)
        enqueued.add((m, s, t, r))

for m in methods:
    if m in deferred:
        continue
    passed = gate.get(m, ('',))[0] == 'pass'
    enqueue_method(m, smoke_only=not passed)
    if os.path.exists(os.path.join(leaf_dir(method_dir(m), *SMOKE_LEAF), 'done')) and m not in gate:
        decide_gate(m)
        if gate[m][0] == 'pass' and not args.smoke_only:
            enqueue_method(m, smoke_only=False)
log(f'deferred until their environment is ready: {deferred}' if deferred else 'all environments ready')

## order: smoke jobs first, then interleave methods (each method makes progress, GPU and CPU jobs mixed)
def sort_pending():
    def key(j):
        smoke = (j.source, j.target, j.rep) == SMOKE_LEAF
        return (0 if j.phase == 'eval' else 1, 0 if smoke else 1, j.rep, DATASETS.index(j.target), DATASETS.index(j.source), j.method)
    pending.sort(key=key)

last_start, last_status, env_wait_start = 0, 0, time.time()

def write_status():
    lines = [f'# Zero-shot benchmark {args.id}', f'updated {datetime.now():%F %T}  |  RAM available {mem_available_gb():.0f} GB  |  disk free {disk_free_gb():.0f} GB', '',
             '| method | done | running | pending | failed | gate |', '|---|---|---|---|---|---|']
    for m in methods:
        g = gate.get(m)
        lines.append(f"| {m} | {done_count[m]}/36 | {sum(j.method == m for j in running) + sum(j.method == m for j, _ in external)} | {sum(j.method == m for j in pending)} | "
                     f"{sum(j.method == m for j in failed)} | {'deferred (env)' if m in deferred else (f'{g[0]} ({g[1]})' if g else 'smoke test')} |")
    lines += ['', '## running'] + [f'- {j.name} gpu={j.gpu} {int((time.time() - j.t0) / 60)} min' for j in running]
    lines += [f'- {j.name} (adopted, pid {pid})' for j, pid in external]
    lines += ['', '## failed (after retries)'] + [f'- {j.name}: {j.leaf}/log_{j.phase}.txt' for j in failed]
    with open(os.path.join(BENCH, 'status.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')

while pending or running or deferred or external:
    ## jobs adopted from an earlier driver instance: once finished, queue their evaluation (or a rerun)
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
        if os.path.exists(os.path.join(job.leaf, 'done')):
            done_count[job.method] += 1
            if (job.source, job.target, job.rep) == SMOKE_LEAF and job.method not in gate:
                decide_gate(job.method)
                if gate[job.method][0] == 'pass' and not args.smoke_only:
                    enqueue_method(job.method, smoke_only=False)
        else:
            pending.append(Job(job.method, job.source, job.target, job.rep, 'eval' if has_latents(job.leaf) else 'run'))
            log(f'adopted job {job.name} ended; queued {pending[-1].name}')

    ## control files (no restart needed): <BENCH>/retry_<method> re-tests a held or failed method (e.g. after fixing its runner);
    ## <BENCH>/force_<method> runs its full grid whatever the gate says
    for m in methods:
        for kind in ['retry', 'force']:
            ctrl = os.path.join(BENCH, f'{kind}_{m}')
            if not os.path.exists(ctrl):
                continue
            os.remove(ctrl)
            if kind == 'force':
                forced.add(m)
                gate[m] = ('pass', gate.get(m, ('', 'nan', ''))[1], f'forced by {ctrl}'); write_gate()
            elif gate.get(m, ('',))[0] != 'pass':
                gate.pop(m, None); write_gate()
            for j in [j for j in failed if j.method == m]:
                failed.remove(j); enqueued.discard((j.method, j.source, j.target, j.rep))
            if kind == 'retry':
                smoke_leaf = leaf_dir(method_dir(m), *SMOKE_LEAF)
                if os.path.exists(os.path.join(smoke_leaf, 'done')) and gate.get(m, ('',))[0] != 'pass':
                    os.remove(os.path.join(smoke_leaf, 'done'))  # re-run the smoke test with the fixed runner
                    done_count[m] -= 1
                    for f in ['latents_target_eval.npz', 'latents_source_heldout.npz', 'latents_target_eval.h5', 'latents_source_heldout.h5']:
                        if os.path.exists(os.path.join(smoke_leaf, f)):
                            os.remove(os.path.join(smoke_leaf, f))
                enqueued.discard((m,) + SMOKE_LEAF)
            enqueue_method(m, smoke_only=(kind == 'retry' and gate.get(m, ('',))[0] != 'pass'))
            log(f'{kind} requested for {m}')

    ## deferred methods: start them once their environment is ready
    for m in list(deferred):
        if env_ready(m):
            deferred.remove(m); log(f'environment of {m} ready')
            enqueue_method(m, smoke_only=gate.get(m, ('',))[0] != 'pass')
    if deferred and not pending and not running and time.time() - env_wait_start > args.env_wait_hours * 3600:
        log(f'giving up waiting for environments of {deferred}'); break

    ## finished jobs
    for j in list(running):
        if j.proc.poll() is None:
            continue
        running.remove(j); j.finish()
        if j.succeeded():
            if j.phase == 'run':
                pending.append(Job(j.method, j.source, j.target, j.rep, 'eval'))
            else:
                done_count[j.method] += 1
                log(f'done {j.name}')
                if (j.source, j.target, j.rep) == SMOKE_LEAF and j.method not in gate:
                    decide_gate(j.method)
                    if gate[j.method][0] == 'pass' and not args.smoke_only:
                        enqueue_method(j.method, smoke_only=False)
        elif j.attempts < args.max_attempts:
            log(f'failed {j.name} (attempt {j.attempts}), retrying'); j.tried_gpus.append(j.gpu); pending.insert(0, j)
        else:
            log(f'FAILED {j.name}, see {j.leaf}/log_{j.phase}.txt'); failed.append(j)
            if (j.source, j.target, j.rep) == SMOKE_LEAF and j.method not in gate:
                gate[j.method] = ('hold', 'nan', f'smoke test {j.phase} failed'); write_gate()

    ## start new jobs
    sort_pending()
    can_start = time.time() - last_start >= args.start_spacing and mem_available_gb() >= args.min_free_gb and disk_free_gb() >= args.min_disk_gb
    for j in list(pending):
        if not can_start:
            break
        if j.phase == 'run' and not features_ready(j.source, j.target):
            continue  # inputs of this pair still being prepared
        if j.resource == 'eval':
            if sum(r.resource == 'eval' for r in running) >= args.eval_slots:
                continue
            gpu = None
        elif j.resource == 'cpu':
            if sum(r.resource == 'cpu' for r in running) >= args.cpu_slots:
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
            can_start = False  # one data-loading job per spacing interval; evaluations are light and start freely
        else:
            can_start = mem_available_gb() >= args.min_free_gb

    if time.time() - last_status > 60:
        write_status(); last_status = time.time()
    time.sleep(10)

write_status()
log(f'all jobs finished ({sum(done_count.values())} leaves done, {len(failed)} failed); gate: {gate}')

## ------------------------------------------------------------------ stage 5: summary and figures
for script in ['summarize_benchmark.py', 'plot_zeroshot_benchmark.py']:
    if os.path.exists(os.path.join(HERE, script)):
        rc = run_sync([py('eclare_env'), os.path.join(HERE, script), '--id', args.id], os.path.join(BENCH, 'log_summary.txt'), env=dict(base_env, JAX_PLATFORMS='cpu'))
        log(f'{script}: exit code {rc}')
log('benchmark driver finished')
