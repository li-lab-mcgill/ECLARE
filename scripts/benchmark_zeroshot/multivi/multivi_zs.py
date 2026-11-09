"""
Zero-shot benchmark runner: multiVI (Ashuach et al., Nat Methods 2023), scvi_env.
Trained on source training nuclei as paired cells (RNA + ATAC of the same nucleus), with package defaults (MULTIVI.train()).
Target nuclei are not used for training: their RNA and ATAC are embedded separately with the modality-specific encoders
(get_latent_representation(modality='expression' / 'accessibility')), on features filtered on the source (detected in >= 1% of nuclei).
All source training nuclei are used as paired cells; barcodes are carried through and checked against the cell-type labels.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from io_utils import common_argparser, load_pair, save_latents, write_json, RunRecorder, REPLICATE_SEEDS

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import scvi

parser = common_argparser('multiVI zero-shot runner')
parser.add_argument('--min_frac', type=float, default=0.01)
parser.add_argument('--max_epochs', type=int, default=None, help='default: MULTIVI.train() default (testing only)')
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)
scvi.settings.seed = REPLICATE_SEEDS[args.rep]

with rec.phase('load'):
    data = load_pair(args.source, args.target, args.rep, args.inputs_dir)

src_rna, src_atac = data['source_train']['rna'], data['source_train']['atac']
n = src_rna.n_obs
keep_genes = np.asarray((src_rna.X > 0).sum(axis=0)).ravel() >= args.min_frac * n
keep_peaks = np.asarray((src_atac.X > 0).sum(axis=0)).ravel() >= args.min_frac * n


def paired_adata(part):
    rna, atac = data[part]['rna'][:, keep_genes], data[part]['atac'][:, keep_peaks]
    X = sp.hstack([rna.X, atac.X]).tocsr()
    var = pd.DataFrame({'modality': ['Gene Expression'] * rna.n_vars + ['Peaks'] * atac.n_vars}, index=list(rna.var_names) + list(atac.var_names))
    return ad.AnnData(X=X, obs=rna.obs.copy(), var=var)


with rec.phase('train'):
    train = paired_adata('source_train')
    scvi.model.MULTIVI.setup_anndata(train)
    model = scvi.model.MULTIVI(train, n_genes=int(keep_genes.sum()), n_regions=int(keep_peaks.sum()))
    model.train(**({'max_epochs': args.max_epochs} if args.max_epochs else {}))

with rec.phase('embed'):
    for part in ['target_eval', 'source_heldout']:
        q = paired_adata(part)
        scvi.model.MULTIVI.setup_anndata(q)  # register the query like the training data (scvi cannot transfer MULTIVI's fields automatically)
        rna_lat = model.get_latent_representation(adata=q, modality='expression')
        atac_lat = model.get_latent_representation(adata=q, modality='accessibility')
        save_latents(args.outdir, part, rna_lat, atac_lat, q.obs_names)

history = model.history.get('elbo_validation')
write_json(os.path.join(args.outdir, 'info.json'), {
    'method': 'multiVI', 'scvi_tools': scvi.__version__, 'training': 'source training nuclei, paired, MULTIVI.train() defaults (max_epochs=500, early stopping)',
    'epochs_trained': int(len(history)) if history is not None else None, 'n_genes': int(keep_genes.sum()), 'n_peaks': int(keep_peaks.sum()),
    'embedding': 'modality-specific latent means (expression / accessibility)', 'n_source_train': int(n)})
rec.write(n_source_train=int(n))
print('done', flush=True)
