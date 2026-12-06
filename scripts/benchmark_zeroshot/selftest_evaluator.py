"""
Stage 2 of the zero-shot benchmark (eclare_env): checks of the central evaluator before any method is scored.
  1. identity: RNA latents = ATAC latents (+ tiny noise)   -> 1-FOSCTTM close to 1
  2. permutation: ATAC rows shuffled                        -> 1-FOSCTTM close to 0.5 (chance)
  3. regression: CLIP latents saved by the published Fig. 2a run (clip_15122421) reproduce its saved FOSCTTM and iLISI
Writes <outdir>/selftest.json; exit code 1 if a check fails.
  python selftest_evaluator.py --outdir DIR
"""
import os
import sys
from argparse import ArgumentParser

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from io_utils import OUTPATH, INPUTS_DIR, SMOKE_LEAF, load_split, write_json
from evaluate_latents import score

import numpy as np
import pandas as pd

parser = ArgumentParser()
parser.add_argument('--outdir', required=True)
parser.add_argument('--inputs_dir', default=INPUTS_DIR)
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)

rng = np.random.default_rng(0)
_, heldout, meta = load_split(SMOKE_LEAF[1], SMOKE_LEAF[2], args.inputs_dir)
celltypes = meta.loc[heldout, 'cell_type'].values
z = rng.normal(size=(len(heldout), 32)).astype(np.float32)

results, ok = {}, True
identity = score(z, z + 1e-3 * rng.normal(size=z.shape).astype(np.float32), celltypes)
results['identity_1-foscttm'] = 1 - identity.foscttm_score
ok &= results['identity_1-foscttm'] > 0.99

permuted = score(z, z[rng.permutation(len(z))], celltypes)
results['permutation_1-foscttm'] = 1 - permuted.foscttm_score
ok &= 0.45 < results['permutation_1-foscttm'] < 0.55

## regression against the published CLIP run (old dataset names: AD_Anderson_et_al = DLPFC_Anderson, human_dlpfc = DLPFC_Ma).
## Its saved *target* latents were sampled separately for RNA and ATAC (fetch_data_from_loaders(paired=False)), so they cannot be used;
## its saved *source validation* latents are paired (same nuclei, same order), and clip_metrics_source_valid.csv was computed on a random
## paired subsample of 2000 of them: recompute on a random paired subsample of 2000 and compare within sampling noise.
leaf = os.path.join(OUTPATH, 'clip_15122421', 'AD_Anderson_et_al', 'human_dlpfc', '0')
saved = np.load(os.path.join(leaf, 'latents_valid_epoch_099.npz'), allow_pickle=True)
assert (saved['rna_celltypes'] == saved['atac_celltypes']).all()
sub = rng.choice(len(saved['rna']), 2000, replace=False)
regression = score(saved['rna'][sub], saved['atac'][sub], saved['rna_celltypes'][sub])
reference = pd.read_csv(os.path.join(leaf, 'clip_metrics_source_valid.csv'), index_col=0).iloc[:, 0]
results['regression_foscttm'] = {'recomputed': regression.foscttm_score, 'saved': float(reference['foscttm_score'])}
results['regression_ilisi'] = {'recomputed': regression.ilisis, 'saved': float(reference['ilisis'])}
results['regression_nmi'] = {'recomputed': regression.nmi, 'saved': float(reference['nmi'])}
ok &= abs(regression.foscttm_score - float(reference['foscttm_score'])) < 0.02
ok &= abs(regression.ilisis - float(reference['ilisis'])) < 0.05
ok &= abs(regression.nmi - float(reference['nmi'])) < 0.1

results['passed'] = bool(ok)
write_json(os.path.join(args.outdir, 'selftest.json'), results)
print(results, flush=True)
sys.exit(0 if ok else 1)
