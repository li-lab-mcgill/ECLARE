"""
Zero-shot benchmark runner: scCross (Yang et al., Genome Biology 2024), sccross_env (sccross 1.0.7.1), following its RNA+ATAC tutorial:
counts with NB likelihood, RNA PCA / ATAC LSI as first encoder transformation, MNN prior (sccross.data.mnn_prior: MNN-corrected RNA and
ATAC gene activity, GRCh38), configure_dataset (which smooths each dataset's representation over its 20-NN graph), fit_SCCROSS defaults.
scCross treats source RNA and ATAC as two unpaired datasets (it has no paired mode). The gene-set prior (use_gs) is not used: it needs
MSigDB files and its TF-target table is mouse-specific.
Target nuclei: RNA PCA and ATAC LSI with the *source* loadings, smoothed over the 20-NN graph of the same modality's target nuclei as
configure_dataset does for any dataset, then encoded with SCCROSSModel.encode_data (which drops the 50 MNN-prior columns, so these are
zero placeholders for target nuclei: the MNN prior is a training target, not an encoder input). MNN correction scales poorly, so training uses a random subsample of source nuclei (--n_train).
"""
import os
import sys
import shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from io_utils import common_argparser, load_pair, save_latents, write_json, RunRecorder, SourceFittedPCA, SourceFittedLSI, GTF_GRCH38, REPLICATE_SEEDS, gene_coords

import numpy as np
import scipy.sparse as sp
import scanpy as sc
import sccross
from sccross.models.sccross import normalize_sparse


def pin_gpu():
    """scCross's autodevice picks the GPU with the most free memory through NVML, ignoring CUDA_VISIBLE_DEVICES (which it then
    overwrites): mask every other GPU so that it uses the one assigned by the driver (CPU only if none is assigned)"""
    vis = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if vis.isdigit():
        import pynvml
        pynvml.nvmlInit()
        sccross.config.MASKED_GPUS = [i for i in range(pynvml.nvmlDeviceGetCount()) if i != int(vis)]
    else:
        sccross.config.CPU_ONLY = True
pin_gpu()

## exact k-NN (sklearn) for every scanpy.pp.neighbors call, including the one inside sccross configure_dataset: the approximate default
## (pynndescent 0.7.0) fails to compile with numba 0.60 in this environment. Same 20-NN graph definition, computed exactly.
_scanpy_neighbors = sc.pp.neighbors
def _neighbors_exact(adata, *a, **kw):
    kw.setdefault('transformer', 'sklearn')
    return _scanpy_neighbors(adata, *a, **kw)
sc.pp.neighbors = _neighbors_exact

parser = common_argparser('scCross zero-shot runner')
parser.add_argument('--n_train', type=int, default=20000)
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)
N_MNN = 50

with rec.phase('load'):
    data = load_pair(args.source, args.target, args.rep, args.inputs_dir)
## genes with GRCh38 coordinates only, annotated here so that mnn_prior does not re-read the GTF (genes absent from it give NaN coordinates)
coords = gene_coords(args.inputs_dir)
genes = data['source_train']['rna'].var_names
genes = genes[genes.isin(coords.index)]
for part in data:
    r = data[part]['rna'][:, genes].copy()
    for c in ['chrom', 'chromStart', 'chromEnd', 'strand']:
        r.var[c] = coords.loc[genes, c].values
    r.var['chromStart'], r.var['chromEnd'] = r.var['chromStart'].astype(int), r.var['chromEnd'].astype(int)
    data[part]['rna'] = r
rng = np.random.default_rng(REPLICATE_SEEDS[args.rep])
src = data['source_train']
idx = np.sort(rng.choice(src['rna'].n_obs, min(args.n_train, src['rna'].n_obs), replace=False))
rna, atac = src['rna'][idx].copy(), src['atac'][idx].copy()
rna.obs_names, atac.obs_names = [f'rna_{b}' for b in rna.obs_names], [f'atac_{b}' for b in atac.obs_names]  # two unpaired datasets for scCross

with rec.phase('train'):
    pca = SourceFittedPCA(n_components=100, n_top_genes=2000).fit(rna.X)
    lsi = SourceFittedLSI(n_components=100, n_iter=15).fit(atac.X)
    def prepare(r, a):
        r.layers['counts'] = r.X.copy(); r.var['highly_variable'] = pca.hvg_mask
        r.obsm['X_pca'] = pca.transform(r.X)
        a.obsm['X_lsi'] = lsi.transform(a.X)
        r.obs['domain'], a.obs['domain'] = 'scRNA-seq', 'scATAC-seq'
        return r, a
    rna, atac = prepare(rna, atac)
    sccross.data.geneActivity(atac, gtf_file=GTF_GRCH38)  # records the GTF used by mnn_prior
    ## order of scCross's tutorial: configure_dataset first (encoder input = the 100-dim representation, smoothed over the 20-NN graph),
    ## then mnn_prior, which appends 50 MNN-prior dims used only as a training target (split off before the encoder, xalt[:, :-50])
    sccross.models.configure_dataset(rna, 'NB', use_highly_variable=True, use_layer='counts', use_rep='X_pca', use_gs=False)
    sccross.models.configure_dataset(atac, 'NB', use_highly_variable=False, use_rep='X_lsi', use_gs=False)
    sccross.data.mnn_prior([rna, atac])
    tmpdir = os.path.join(args.outdir, 'sccross_tmp')
    model = sccross.models.fit_SCCROSS({'rna': rna, 'atac': atac}, fit_kws={'directory': tmpdir})

def smoothed(adata, rep):
    """configure_dataset's input smoothing for a dataset of new nuclei (20-NN graph of the same nuclei, row-normalized, self-loops),
    then 50 placeholder MNN-prior columns, which encode_data splits off before the encoder (the prior is a training target only)"""
    sc.pp.neighbors(adata, key_added='gcn', use_rep=rep, n_neighbors=20)
    adj = normalize_sparse(adata.obsp['gcn_connectivities'])
    adj.setdiag(1)
    adata.obsm[rep] = np.hstack([np.asarray(adj @ adata.obsm[rep]), np.zeros((adata.n_obs, N_MNN), dtype=np.float32)])
    return adata

with rec.phase('embed'):
    for part in ['target_eval', 'source_heldout']:
        r, a = prepare(data[part]['rna'].copy(), data[part]['atac'].copy())
        r, a = smoothed(r, 'X_pca'), smoothed(a, 'X_lsi')
        save_latents(args.outdir, part, model.encode_data('rna', r), model.encode_data('atac', a), data[part]['rna'].obs_names)

shutil.rmtree(tmpdir, ignore_errors=True)
write_json(os.path.join(args.outdir, 'info.json'), {
    'method': 'scCross', 'sccross': getattr(sccross, '__version__', '1.0.7.1'), 'n_train_nuclei_per_modality': int(len(idx)),
    'rna': 'NB on counts of 2000 HVG; PCA 100 (source)', 'atac': 'NB on counts of all shared peaks; LSI 100 (source)',
    'prior': 'mnn_prior (gene activity, gencode v38); gene-set prior off', 'training': 'fit_SCCROSS defaults'})
rec.write(n_source_train=int(len(idx)))
print('done', flush=True)
