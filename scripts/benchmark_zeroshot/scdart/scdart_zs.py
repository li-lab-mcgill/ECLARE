"""
Zero-shot benchmark runner: scDART (Zhang et al., Genome Biology 2022), scdart_env, using the package installed in scdart_env (same code as
scripts/benchmark_diagonal/scDART/scDART) with the settings of its demo notebook (500 epochs, latent_dim 4, ts [30, 50, 70], use_potential,
k = 10). scDART needs a gene-peak prior ('reg', peaks x genes): peaks within the gene body or 2 kb upstream of the TSS (GRCh38).
Trained on a random subsample of source training nuclei (dense pairwise diffusion distances; 10000 nuclei)
restricted to 2000 HVGs of the source and the peaks linked to them. Target RNA and ATAC nuclei are embedded separately (transform).
"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from io_utils import common_argparser, load_pair, save_latents, write_json, RunRecorder, gene_coords, gene_peak_mask, normalize_log1p, seurat_hvg, REPLICATE_SEEDS

import numpy as np
import torch
import scDART  # installed in scdart_env (identical to scripts/benchmark_diagonal/scDART/scDART/scDART)

parser = common_argparser('scDART zero-shot runner')
parser.add_argument('--n_train', type=int, default=10000)
parser.add_argument('--n_hvg', type=int, default=2000)
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.environ['device'] = str(device)  # read by scDART.diffusion_dist

with rec.phase('load'):
    data = load_pair(args.source, args.target, args.rep, args.inputs_dir)
    coords = gene_coords(args.inputs_dir)
    src_rna, src_atac = data['source_train']['rna'], data['source_train']['atac']
    with_coords = src_rna.var_names.isin(coords.index)
    hvg = seurat_hvg(normalize_log1p(src_rna.X[:, with_coords]), args.n_hvg)
    genes = src_rna.var_names[with_coords][hvg]
    mask = gene_peak_mask(genes, src_atac.var_names, args.inputs_dir)
    linked = np.asarray(mask.sum(axis=1)).ravel() > 0
    peaks = src_atac.var_names[linked]
    reg = mask[linked].toarray().astype(np.float32)

rng = np.random.default_rng(REPLICATE_SEEDS[args.rep])
train_idx = np.sort(rng.choice(src_rna.n_obs, min(args.n_train, src_rna.n_obs), replace=False))

def dense(part, idx=None):
    """per-cell preprocessing only: RNA library-size normalized and log-transformed, ATAC binarized"""
    rna, atac = data[part]['rna'][:, genes], data[part]['atac'][:, peaks]
    if idx is not None:
        rna, atac = rna[idx], atac[idx]
    lib = np.asarray(rna.X.sum(axis=1)).ravel(); lib[lib == 0] = 1
    rna_x = np.log1p(rna.X.toarray().astype(np.float32) / lib[:, None] * 1e4)
    atac_x = (atac.X.toarray() > 0).astype(np.float32)
    return rna_x, atac_x

with rec.phase('train'):
    rna_tr, atac_tr = dense('source_train', train_idx)
    ## settings of scDART's demo (Examples/demo.ipynb): latent_dim 4, lr 3e-4, 500 epochs, ts [30, 50, 70], use_potential, k = 10
    model = scDART.scDART(n_epochs=500, latent_dim=4, learning_rate=3e-4, ts=[30, 50, 70], use_anchor=False, use_potential=True, k=10,
                          reg_d=1, reg_g=1, reg_mmd=1, l_dist_type='kl', seed=REPLICATE_SEEDS[args.rep], device=device)
    model = model.fit(rna_count=rna_tr, atac_count=atac_tr, reg=reg, rna_anchor=None, atac_anchor=None)

with rec.phase('embed'):
    for part in ['target_eval', 'source_heldout']:
        rna_x, atac_x = dense(part)
        rna_lat, atac_lat = model.transform(rna_count=rna_x, atac_count=atac_x)
        save_latents(args.outdir, part, rna_lat, atac_lat, data[part]['rna'].obs_names)

write_json(os.path.join(args.outdir, 'info.json'), {
    'method': 'scDART', 'settings': 'demo notebook: n_epochs 500, latent_dim 4, lr 3e-4, ts [30,50,70], use_potential True, k 10, l_dist_type kl',
    'inputs': 'RNA library-size normalized (1e4) + log1p, ATAC binarized',
    'n_train_nuclei': int(len(train_idx)), 'n_genes': int(len(genes)), 'n_peaks': int(len(peaks)), 'prior_nonzeros': int(reg.sum()),
    'prior': 'peaks within gene body or 2 kb upstream of TSS (gencode v38)'})
rec.write(n_source_train=int(len(train_idx)))
print('done', flush=True)
