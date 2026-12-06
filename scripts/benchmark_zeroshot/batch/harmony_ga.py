"""
batch effects baseline with explicit batch correction by simple preprocessing: RNA and ATAC gene activity in one gene space, PCA, then Harmony
(Korsunsky et al., Nat Methods 2019) over modality and the batch label: the common RNA + gene-activity co-embedding (Signac / ArchR style)
with Harmony as the integration step.
  RNA: library-size-normalised log1p counts of the target genes; ATAC: gene activity (counts in peaks overlapping the gene body + 2 kb
  upstream), same normalisation; genes: 2000 RNA HVGs of the training nuclei that have gene activity; each modality z-scored with its own
  training-nuclei mean / SD; PCA (50) fitted on the concatenated training nuclei (--n_train per modality, pairing hidden); the evaluation
  nuclei are projected and Harmony (harmonypy 0.0.10 defaults) is run on them with vars [modality, batch] ([modality] with --no_batch).
Transductive (Harmony fitted on the evaluation nuclei). Batch label: --batch_key (auto: synthetic batch, MDD sequencing batch, else donor;
MDD RNA and ATAC sequencing batches are distinct labels).
"""
import os
import sys
os.environ.setdefault('MKL_THREADING_LAYER', 'GNU')  # MKL + scikit-learn's OpenMP otherwise oversubscribe (runs took > 1 h instead of 2 min)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from io_utils import (native_argparser, load_native, save_native, write_json, RunRecorder, attach_batch, resolve_batch_key, normalize_log1p,
                      seurat_hvg, gene_peak_mask, gene_activity, OUTPATH, REPLICATE_SEEDS)
sys.path.insert(0, os.environ.get('HARMONY_LIB', os.path.join(os.environ['OUTPATH'], 'zeroshot_setup/pylib_harmony')))

import numpy as np
import pandas as pd
import harmonypy
from sklearn.decomposition import PCA

parser = native_argparser('Harmony on RNA + gene activity (batch effects baseline)')
parser.add_argument('--batch_key', default='auto')
parser.add_argument('--no_batch', action='store_true', help='Harmony over modality only (no batch correction)')
parser.add_argument('--n_train', type=int, default=20000)
parser.add_argument('--n_pcs', type=int, default=50)
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)
seed = REPLICATE_SEEDS[args.rep]

with rec.phase('load'):
    data = load_native(args.target, args.rep, n_train=args.n_train, inputs_dir=args.inputs_dir)
    key = resolve_batch_key(args.target, args.batch_key, args.inputs_dir)
    attach_batch(data, args.target, key, args.inputs_dir)
    tr, ev = data['target_train'], data['target_eval']
    genes, peaks = tr['rna'].var_names, tr['atac'].var_names
    mask = gene_peak_mask(genes, peaks, args.inputs_dir)

with rec.phase('train'):
    R_tr = normalize_log1p(tr['rna'].X)
    G_tr = normalize_log1p(gene_activity(tr['atac'].X, mask))
    ga_idx = np.where(np.asarray(mask.sum(axis=0)).ravel() > 0)[0]  # genes with at least one linked peak
    hvg = np.zeros(len(genes), dtype=bool)
    hvg[ga_idx[seurat_hvg(R_tr[:, ga_idx], n_top=2000)]] = True
    stats = {}

    def z(X, m, fit=False):
        X = np.asarray(X[:, hvg].todense(), dtype=np.float32)
        if fit:
            stats[m] = (X.mean(0), np.maximum(X.std(0), 1e-6))
        return np.clip((X - stats[m][0]) / stats[m][1], -10, 10)

    Ztr = np.vstack([z(R_tr, 'rna', True), z(G_tr, 'atac', True)])
    pca = PCA(n_components=args.n_pcs, random_state=seed).fit(Ztr)
    del Ztr, R_tr, G_tr

with rec.phase('embed'):
    P = np.vstack([pca.transform(z(normalize_log1p(ev['rna'].X), 'rna')), pca.transform(z(normalize_log1p(gene_activity(ev['atac'].X, mask)), 'atac'))])
    meta = pd.DataFrame({'modality': ['rna'] * ev['rna'].n_obs + ['atac'] * ev['atac'].n_obs,
                         'batch': list(ev['rna'].obs['batch'].astype(str)) + list(ev['atac'].obs['batch'].astype(str))})
    if args.target == 'MDD':  # distinct RNA / ATAC sequencing batches
        meta['batch'] = meta['modality'] + ':' + meta['batch']
    ho = harmonypy.run_harmony(P.astype(np.float64), meta, ['modality'] if args.no_batch else ['modality', 'batch'], random_state=seed, verbose=False)
    H = np.asarray(ho.Z_corr.T, dtype=np.float32)
    save_native(args.outdir, args.target, ev, H[:ev['rna'].n_obs], H[ev['rna'].n_obs:])

write_json(os.path.join(args.outdir, 'info.json'), {
    'method': 'Harmony (RNA + gene activity)', 'mode': 'transductive (Harmony on the evaluation nuclei)', 'harmonypy': '0.0.10',
    'vars_use': ['modality'] if args.no_batch else ['modality', key], 'n_genes': int(hvg.sum()), 'n_pcs': args.n_pcs,
    'n_train_per_modality': {m: int(tr[m].n_obs) for m in tr}})
rec.write()
print('done', flush=True)
