#!/usr/bin/env python
"""Regenerate the figures, tables and quoted numbers of the revised manuscript from the deposited intermediate files (Tier 1).

    python reproducibility/run_tier1.py --list                    # steps and the display items they produce
    python reproducibility/run_tier1.py --steps fig2a fig3b       # selected steps
    python reproducibility/run_tier1.py --group fig3              # every step whose id starts with fig3
    python reproducibility/run_tier1.py --all

Environment: the manuscript environment (envs/manuscript/), run from any folder. Paths:
  OUTPATH   folder that holds the deposited intermediate files (the unpacked Zenodo bundle, same layout as the original outputs);
            outputs are written into it, next to the files they replace
  DATAPATH  folder of the input datasets (needed only by steps that read raw data: fig3a_umap, si_dev_*, fig5*, si_devmdd_*)
  ZS_INPUTS benchmark inputs (default $OUTPATH/zeroshot_inputs)
  RSCRIPT   Rscript of the rgreat_env environment (step si_great_r; default: Rscript on PATH)
ECLARE_OUTPATH / ECLARE_DATAPATH are accepted too. Steps are listed in reproducibility/tier1/steps.tsv (run them in that order:
later steps can read files written by earlier ones).
"""
import argparse
import csv
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def load_steps():
    with open(os.path.join(HERE, 'tier1', 'steps.tsv')) as f:
        return list(csv.DictReader(f, delimiter='\t'))


def environment():
    env = dict(os.environ)
    for new, old in (('ECLARE_OUTPATH', 'OUTPATH'), ('ECLARE_DATAPATH', 'DATAPATH')):
        if not env.get(old) and env.get(new):
            env[old] = env[new]
    if not env.get('OUTPATH'):
        sys.exit('set OUTPATH (or ECLARE_OUTPATH) to the folder holding the deposited intermediate files')
    env.setdefault('ZS_INPUTS', os.path.join(env['OUTPATH'], 'zeroshot_inputs'))
    env.setdefault('ECLARE_ROOT', REPO)
    env.setdefault('PY', sys.executable)
    env.setdefault('RSCRIPT', 'Rscript')
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        env.setdefault(k, '8')
    env.setdefault('MKL_THREADING_LAYER', 'GNU')  # avoids an MKL / GNU OpenMP clash after importing scanpy
    env.setdefault('PYTHONNOUSERSITE', '1')
    return env


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--steps', nargs='+', default=[])
    ap.add_argument('--group', nargs='+', default=[], help='step id prefixes, e.g. fig2 fig3 si tab')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--dry_run', action='store_true', help='print the commands only')
    ap.add_argument('--keep_going', action='store_true', help='continue after a failed step')
    ap.add_argument('--log_dir', default=None, help='default: $OUTPATH/tier1_logs')
    a = ap.parse_args()
    steps = load_steps()
    if a.list:
        w = max(len(s['id']) for s in steps)
        for s in steps:
            print(f"{s['id']:<{w}}  {s['items']}")
        return
    chosen = [s for s in steps if a.all or s['id'] in a.steps or any(s['id'].startswith(g) for g in a.group)]
    unknown = set(a.steps) - {s['id'] for s in steps}
    if unknown:
        sys.exit(f'unknown steps: {sorted(unknown)} (see --list)')
    if not chosen:
        sys.exit('nothing selected: use --steps, --group or --all (see --list)')
    env = environment()
    log_dir = a.log_dir or os.path.join(env['OUTPATH'], 'tier1_logs')
    failed = []
    for s in chosen:
        cmd = f"cd {os.path.join(REPO, s['workdir'])} && {s['command']}"
        print(f"=== {s['id']} ({s['items']})\n    {s['command']}", flush=True)
        if a.dry_run:
            continue
        os.makedirs(log_dir, exist_ok=True)
        t0 = time.time()
        with open(os.path.join(log_dir, s['id'] + '.log'), 'w') as log:
            rc = subprocess.run(['bash', '-c', cmd], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        missing = [o for o in s['outputs'].split(';') if o and not os.path.exists(os.path.join(env['OUTPATH'], o))]
        status = 'ok' if rc == 0 and not missing else f'FAILED (exit {rc}' + (f', missing {missing}' if missing else '') + ')'
        print(f'    {status} in {time.time() - t0:.0f} s (log {os.path.join(log_dir, s["id"] + ".log")})', flush=True)
        if status != 'ok':
            failed.append(s['id'])
            if not a.keep_going:
                break
    if failed:
        sys.exit(f'failed steps: {failed}')


if __name__ == '__main__':
    main()
