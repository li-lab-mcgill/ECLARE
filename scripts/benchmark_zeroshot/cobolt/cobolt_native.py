"""
Native-protocol runner: Cobolt (Gong et al., Genome Biology 2021), cobolt_env (GitHub epurdom/cobolt), in its intended mosaic setting:
paired multiome reference data (the brain datasets other than the target; all four for MDD; --n_ref nuclei each, the same paired data the
ECLARE teachers use) jointly modelled with the target's own single-modality nuclei (RNA-only and ATAC-only, pairing hidden), as in the
Cobolt tutorial (SNARE-seq + single-modality data): features filtered on the paired data (filter_features(upper_quantile=0.99,
lower_quantile=0.7)), n_latent 10, learning rate 0.001 (halved after a divergence; the package default 0.005 diverged), 100 epochs, then calc_all_latent (single-modality posteriors mapped onto the joint
posterior, as Cobolt does for every non-paired cell). Each dataset is its own batch (Cobolt's dataset-specific intercept and slope).
Transductive: Cobolt only embeds the cells it was fitted on, so the target evaluation nuclei are included as single-modality cells
(RNA-only and ATAC-only under unrelated barcodes) alongside a random subsample of target training nuclei (--n_train per modality).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from io_utils import native_argparser, load_native, reference_datasets, save_native, write_json, RunRecorder, REPLICATE_SEEDS

import random
import numpy as np
import scipy.sparse as sp
import anndata as ad
import torch
from cobolt.utils import SingleData, MultiomicDataset
from cobolt.model import Cobolt

parser = native_argparser('Cobolt native-protocol runner')
parser.add_argument('--n_ref', type=int, default=10000, help='paired nuclei per reference dataset')
parser.add_argument('--n_train', type=int, default=20000, help='target training nuclei per modality (evaluation nuclei are added)')
parser.add_argument('--n_latent', type=int, default=10)
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--lr', type=float, default=0.001, help='initial learning rate; halved after a divergence (Cobolt\'s own advice), down to 1.25e-4')
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)
seed = REPLICATE_SEEDS[args.rep]
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
refs = reference_datasets(args.target)

with rec.phase('load'):
    data = load_native(args.target, args.rep, refs=refs, n_train=args.n_train, n_ref=args.n_ref, inputs_dir=args.inputs_dir)
tr, ev = data['target_train'], data['target_eval']

## features: Cobolt tutorial filter on the paired (reference) data, then the same features for every dataset
ref_rna = ad.concat([data['refs'][s]['rna'] for s in refs], merge='same')
ref_atac = ad.concat([data['refs'][s]['atac'] for s in refs], merge='same')
def tutorial_filter(X, min_count=10, min_cell=5, upper_quantile=0.99, lower_quantile=0.7):
    """cobolt SingleData.filter_features, same criteria, on 1-D arrays (the package version passes np.matrix column sums to
    np.quantile, which fails with recent numpy)"""
    X = sp.csr_matrix(X)
    count = np.asarray(X.sum(axis=0)).ravel()
    n = np.asarray((X != 0).sum(axis=0)).ravel()
    return (n > min_cell) & (count > min_count) & (count >= np.quantile(count, lower_quantile)) & (count <= np.quantile(count, upper_quantile))


keep = {}
for m, a in [('GeneExpr', ref_rna), ('ChromAccess', ref_atac)]:
    keep[m] = np.asarray(a.var_names)[tutorial_filter(a.X)]
del ref_rna, ref_atac
genes, peaks = keep['GeneExpr'], keep['ChromAccess']


def single(modality, dataset, a, barcodes):
    feats = genes if modality == 'GeneExpr' else peaks
    return SingleData(modality, dataset, feats, sp.csr_matrix(a[:, feats].X).astype(np.float32), np.asarray(barcodes))


with rec.phase('train'):
    parts = []
    for s in refs:  # paired: same barcodes in both modalities of the dataset
        r, a = data['refs'][s]['rna'], data['refs'][s]['atac']
        parts += [single('GeneExpr', s, r, r.obs_names), single('ChromAccess', s, a, a.obs_names)]
    ## target single-modality cells: training nuclei (already renamed rna_/atac_) + evaluation nuclei (renamed the same way)
    t_rna = ad.concat([tr['rna'], ev['rna']], merge='same'); t_rna.obs_names = list(tr['rna'].obs_names) + [f'rna_{b}' for b in ev['rna'].obs_names]
    t_atac = ad.concat([tr['atac'], ev['atac']], merge='same'); t_atac.obs_names = list(tr['atac'].obs_names) + [f'atac_{b}' for b in ev['atac'].obs_names]
    parts += [single('GeneExpr', 'target', t_rna, t_rna.obs_names), single('ChromAccess', 'target', t_atac, t_atac.obs_names)]
    dataset = MultiomicDataset.from_singledata(*parts)
    print(dataset, flush=True)
    lr, attempts = args.lr, []
    while True:  # Cobolt raises 'DIVERGED. Try a smaller learning rate.' when the loss becomes NaN
        torch.manual_seed(seed)
        model = Cobolt(dataset=dataset, n_latent=args.n_latent, lr=lr)
        try:
            model.train(num_epochs=args.epochs)
            attempts.append({'lr': lr, 'result': 'ok'})
            break
        except ValueError as e:
            if 'DIVERGED' not in str(e) or lr / 2 < 1.25e-4:
                raise
            attempts.append({'lr': lr, 'result': f'diverged at epoch {model.epoch}'})
            print(f'diverged with lr={lr} at epoch {model.epoch}; retrying with lr={lr / 2}', flush=True)
            lr /= 2

with rec.phase('embed'):
    model.calc_all_latent()
    latent, barcode = model.get_all_latent()
    pos = {b: i for i, b in enumerate(barcode)}
    lat = {m: latent[[pos[f'target~{m}_{b}'] for b in ev[m].obs_names]] for m in ['rna', 'atac']}
    save_native(args.outdir, args.target, ev, lat['rna'], lat['atac'])

write_json(os.path.join(args.outdir, 'info.json'), {
    'method': 'Cobolt', 'mode': 'transductive', 'references': refs, 'n_ref_per_dataset': args.n_ref,
    'settings': {'n_latent': args.n_latent, 'epochs': args.epochs, 'lr': model.lr, 'lr_attempts': attempts, 'batch_size': model.batch_size,
                 'feature_filter': 'upper_quantile 0.99, lower_quantile 0.7 on the paired reference data'},
    'n_genes': int(len(genes)), 'n_peaks': int(len(peaks)), 'n_target_cells': {'rna': int(t_rna.n_obs), 'atac': int(t_atac.n_obs)},
    'embedding': 'calc_all_latent (joint posterior; single-modality posteriors corrected onto it), get_all_latent(correction=True)',
    'final_loss': float(model.history['loss'][-1])})
rec.write(n_target_rna=int(t_rna.n_obs), n_target_atac=int(t_atac.n_obs))
print('done', flush=True)
