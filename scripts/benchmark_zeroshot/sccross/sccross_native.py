"""
Native-protocol runner: scCross (Yang et al., Genome Biology 2024), sccross_env (sccross 1.0.7.1), following its RNA+ATAC tutorial on the
target's own nuclei as two unpaired datasets (pairing hidden): counts with NB likelihood, RNA 2000 HVGs + PCA 100, ATAC LSI 100,
configure_dataset (20-NN smoothing of each dataset's representation), then mnn_prior (MNN-corrected RNA and ATAC gene activity, GRCh38),
fit_SCCROSS defaults. Gene-set prior (use_gs) off: it needs MSigDB files and its TF-target table is mouse-specific.
Transductive, as in the tutorial: the evaluation nuclei are part of the fitted datasets (a random subsample of target training nuclei,
--n_train per modality, plus all evaluation nuclei; RNA and ATAC barcodes renamed so that no pairing is visible), and their embeddings
are read from the fitted datasets (encode_data). PCA and LSI are fitted on all nuclei of the run, as the tutorial does.
"""
import os
import sys
import shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from io_utils import native_argparser, load_native, save_native, write_json, RunRecorder, SourceFittedPCA, SourceFittedLSI, GTF_GRCH38, gene_coords

import numpy as np
import anndata as ad
import scanpy as sc
import sccross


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

_scanpy_neighbors = sc.pp.neighbors
def _neighbors_exact(adata, *a, **kw):  # exact k-NN: pynndescent 0.7.0 fails to compile with numba 0.60 in this environment
    kw.setdefault('transformer', 'sklearn')
    return _scanpy_neighbors(adata, *a, **kw)
sc.pp.neighbors = _neighbors_exact

parser = native_argparser('scCross native-protocol runner')
parser.add_argument('--n_train', type=int, default=20000)
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)

with rec.phase('load'):
    data = load_native(args.target, args.rep, n_train=args.n_train, inputs_dir=args.inputs_dir)
coords = gene_coords(args.inputs_dir)
genes = data['target_train']['rna'].var_names
genes = genes[genes.isin(coords.index)]
ev = data['target_eval']
## one dataset per modality: training nuclei + evaluation nuclei (renamed like the training nuclei), shuffled together
rng = np.random.default_rng(args.rep)
fitted = {}
for m in ['rna', 'atac']:
    e = ev[m].copy(); e.obs_names = [f'{m}_{b}' for b in e.obs_names]
    a = ad.concat([data['target_train'][m], e], merge='same')
    a = a[rng.permutation(a.n_obs)].copy()
    fitted[m] = a
rna, atac = fitted['rna'][:, genes].copy(), fitted['atac']
for c in ['chrom', 'chromStart', 'chromEnd', 'strand']:
    rna.var[c] = coords.loc[genes, c].values
rna.var['chromStart'], rna.var['chromEnd'] = rna.var['chromStart'].astype(int), rna.var['chromEnd'].astype(int)

with rec.phase('train'):
    pca = SourceFittedPCA(n_components=100, n_top_genes=2000).fit(rna.X)
    lsi = SourceFittedLSI(n_components=100, n_iter=15).fit(atac.X)
    rna.layers['counts'] = rna.X.copy(); rna.var['highly_variable'] = pca.hvg_mask
    rna.obsm['X_pca'] = pca.transform(rna.X)
    atac.obsm['X_lsi'] = lsi.transform(atac.X)
    rna.obs['domain'], atac.obs['domain'] = 'scRNA-seq', 'scATAC-seq'
    sccross.data.geneActivity(atac, gtf_file=GTF_GRCH38)
    sccross.models.configure_dataset(rna, 'NB', use_highly_variable=True, use_layer='counts', use_rep='X_pca', use_gs=False)
    sccross.models.configure_dataset(atac, 'NB', use_highly_variable=False, use_rep='X_lsi', use_gs=False)
    sccross.data.mnn_prior([rna, atac])
    tmpdir = os.path.join(args.outdir, 'sccross_tmp')
    model = sccross.models.fit_SCCROSS({'rna': rna, 'atac': atac}, fit_kws={'directory': tmpdir})

with rec.phase('embed'):
    z = {'rna': model.encode_data('rna', rna), 'atac': model.encode_data('atac', atac)}
    lat = {}
    for m, a in [('rna', rna), ('atac', atac)]:
        pos = {b: i for i, b in enumerate(a.obs_names)}
        lat[m] = z[m][[pos[f'{m}_{b}'] for b in ev[m].obs_names]]
    save_native(args.outdir, args.target, ev, lat['rna'], lat['atac'])

shutil.rmtree(tmpdir, ignore_errors=True)
write_json(os.path.join(args.outdir, 'info.json'), {
    'method': 'scCross', 'mode': 'transductive', 'sccross': getattr(sccross, '__version__', '1.0.7.1'),
    'n_fitted': {'rna': int(rna.n_obs), 'atac': int(atac.n_obs)}, 'n_eval': {'rna': int(ev['rna'].n_obs), 'atac': int(ev['atac'].n_obs)},
    'rna': 'NB on counts of 2000 HVG; PCA 100', 'atac': 'NB on counts of all target peaks; LSI 100',
    'prior': 'mnn_prior (gene activity, gencode v38); gene-set prior off', 'training': 'fit_SCCROSS defaults'})
rec.write(n_fitted_rna=int(rna.n_obs), n_fitted_atac=int(atac.n_obs))
print('done', flush=True)
