"""
Native-protocol runner: scDART (Zhang et al., Genome Biology 2022), scdart_env, trained on the target's own nuclei as unpaired RNA and ATAC
(scDART is a diagonal method: it never uses pairing), with the settings of its demo notebook (500 epochs, latent_dim 4, ts [30, 50, 70],
use_potential, k = 10) and a GRCh38 gene-peak prior (peaks within the gene body or 2 kb upstream of the TSS).
Training: random subsample of target training nuclei per modality (--n_train; dense pairwise diffusion distances), restricted to 2000 HVGs
of the target training RNA and the peaks linked to them. Inductive: evaluation nuclei are embedded with transform.
"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from io_utils import native_argparser, load_native, save_native, write_json, RunRecorder, gene_coords, gene_peak_mask, normalize_log1p, seurat_hvg, REPLICATE_SEEDS

import numpy as np
import torch
import scDART

parser = native_argparser('scDART native-protocol runner')
parser.add_argument('--n_train', type=int, default=10000)
parser.add_argument('--n_hvg', type=int, default=2000)
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.environ['device'] = str(device)  # read by scDART.diffusion_dist

with rec.phase('load'):
    data = load_native(args.target, args.rep, n_train=args.n_train, inputs_dir=args.inputs_dir)
    coords = gene_coords(args.inputs_dir)
    tr_rna, tr_atac = data['target_train']['rna'], data['target_train']['atac']
    with_coords = tr_rna.var_names.isin(coords.index)
    hvg = seurat_hvg(normalize_log1p(tr_rna.X[:, with_coords]), args.n_hvg)
    genes = tr_rna.var_names[with_coords][hvg]
    mask = gene_peak_mask(genes, tr_atac.var_names, args.inputs_dir)
    linked = np.asarray(mask.sum(axis=1)).ravel() > 0
    peaks = tr_atac.var_names[linked]
    reg = mask[linked].toarray().astype(np.float32)


def dense(part):
    """per-cell preprocessing only: RNA library-size normalized and log-transformed, ATAC binarized"""
    rna, atac = data[part]['rna'][:, genes], data[part]['atac'][:, peaks]
    lib = np.asarray(rna.X.sum(axis=1)).ravel(); lib[lib == 0] = 1
    rna_x = np.log1p(rna.X.toarray().astype(np.float32) / lib[:, None] * 1e4)
    atac_x = (atac.X.toarray() > 0).astype(np.float32)
    return rna_x, atac_x

with rec.phase('train'):
    rna_tr, atac_tr = dense('target_train')
    model = scDART.scDART(n_epochs=500, latent_dim=4, learning_rate=3e-4, ts=[30, 50, 70], use_anchor=False, use_potential=True, k=10,
                          reg_d=1, reg_g=1, reg_mmd=1, l_dist_type='kl', seed=REPLICATE_SEEDS[args.rep], device=device)
    model = model.fit(rna_count=rna_tr, atac_count=atac_tr, reg=reg, rna_anchor=None, atac_anchor=None)

with rec.phase('embed'):
    rna_x, atac_x = dense('target_eval')
    rna_lat, atac_lat = model.transform(rna_count=rna_x, atac_count=atac_x)
    save_native(args.outdir, args.target, data['target_eval'], rna_lat, atac_lat)

write_json(os.path.join(args.outdir, 'info.json'), {
    'method': 'scDART', 'mode': 'inductive', 'settings': 'demo notebook: n_epochs 500, latent_dim 4, lr 3e-4, ts [30,50,70], use_potential True, k 10, l_dist_type kl',
    'inputs': 'RNA library-size normalized (1e4) + log1p, ATAC binarized',
    'n_train': {'rna': int(rna_tr.shape[0]), 'atac': int(atac_tr.shape[0])}, 'n_genes': int(len(genes)), 'n_peaks': int(len(peaks)),
    'prior_nonzeros': int(reg.sum()), 'prior': 'peaks within gene body or 2 kb upstream of TSS (gencode v38)'})
rec.write(n_train_rna=int(rna_tr.shape[0]), n_train_atac=int(atac_tr.shape[0]))
print('done', flush=True)
