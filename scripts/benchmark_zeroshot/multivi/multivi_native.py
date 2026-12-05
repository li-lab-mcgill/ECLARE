"""
Native-protocol runner: multiVI (Ashuach et al., Nat Methods 2023), scvi_env, in its intended mosaic setting: a paired multiome reference
(the brain datasets other than the target; all four for MDD; --n_ref nuclei each, the same paired data the ECLARE teachers use) plus the
target's own single-modality nuclei (RNA-only and ATAC-only training nuclei, pairing hidden), as in the scvi-tools multiVI tutorial
(organize_multiome_anndatas layout, batch_key = modality), with the dataset as an additional categorical covariate. Features: genes and
target peaks shared by the target and all reference datasets, detected in >= 1% of the nuclei measuring that modality.
Inductive: target evaluation nuclei are embedded separately with the modality-specific encoders (get_latent_representation(modality=...)).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from io_utils import native_argparser, load_native, reference_datasets, save_native, write_json, RunRecorder, REPLICATE_SEEDS, attach_batch, resolve_batch_key

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import scvi

parser = native_argparser('multiVI native-protocol runner')
parser.add_argument('--n_ref', type=int, default=10000, help='paired nuclei per reference dataset')
parser.add_argument('--n_train', type=int, default=20000, help='target training nuclei per modality')
parser.add_argument('--min_frac', type=float, default=0.01)
parser.add_argument('--max_epochs', type=int, default=None, help='default: MULTIVI.train() default (testing only)')
parser.add_argument('--batch_key', default=None, help='batch effects: batch label as an extra categorical covariate (scvi-tools batch correction: the '
                    'decoder explains batch; reference nuclei: their donor) - donor / techbatch / synbatch; auto = synbatch, MDD techbatch, else donor')
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)
scvi.settings.seed = REPLICATE_SEEDS[args.rep]
refs = reference_datasets(args.target)

with rec.phase('load'):
    data = load_native(args.target, args.rep, refs=refs, n_train=args.n_train, n_ref=args.n_ref, inputs_dir=args.inputs_dir)
if args.batch_key:
    args.batch_key = resolve_batch_key(args.target, args.batch_key, args.inputs_dir)
    attach_batch(data, args.target, args.batch_key, args.inputs_dir)
tr, ev = data['target_train'], data['target_eval']
ref_rna = ad.concat([data['refs'][s]['rna'] for s in refs], merge='same')
ref_atac = ad.concat([data['refs'][s]['atac'] for s in refs], merge='same')
for s in refs:
    assert (data['refs'][s]['rna'].obs_names == data['refs'][s]['atac'].obs_names).all()
ref_rna.obs['dataset'] = ref_rna.obs['part'].str.replace('ref_', '', regex=False)

## features detected in >= min_frac of the nuclei that measure the modality (reference + target training nuclei)
det = lambda Xs: sum(np.asarray((X > 0).sum(axis=0)).ravel() for X in Xs) / sum(X.shape[0] for X in Xs)
keep_genes = det([ref_rna.X, tr['rna'].X]) >= args.min_frac
keep_peaks = det([ref_atac.X, tr['atac'].X]) >= args.min_frac
genes, peaks = ref_rna.var_names[keep_genes], ref_atac.var_names[keep_peaks]
assert (tr['rna'].var_names == ref_rna.var_names).all() and (tr['atac'].var_names == ref_atac.var_names).all()
MODALITIES = ['paired', 'expression', 'accessibility']
DATASETS_ALL = refs + [args.target]
COVS = ['dataset'] + (['batch'] if args.batch_key else [])
BATCHES_ALL = sorted(set(ref_rna.obs['batch']) | set(tr['rna'].obs['batch']) | set(tr['atac'].obs['batch'])) if args.batch_key else None


def mosaic(rna=None, atac=None, modality='paired', dataset=None, obs_names=None, batch=None):
    """cells x (genes, peaks) counts; the unmeasured modality is all zeros (scvi organize_multiome_anndatas layout)"""
    n = (rna if rna is not None else atac).n_obs
    Xr = rna[:, genes].X if rna is not None else sp.csr_matrix((n, len(genes)), dtype=np.float32)
    Xa = atac[:, peaks].X if atac is not None else sp.csr_matrix((n, len(peaks)), dtype=np.float32)
    obs = pd.DataFrame(index=obs_names if obs_names is not None else (rna if rna is not None else atac).obs_names)
    obs['modality'] = pd.Categorical([modality] * n, categories=MODALITIES)
    obs['dataset'] = pd.Categorical(dataset if dataset is not None else [args.target] * n, categories=DATASETS_ALL)
    if args.batch_key:  # evaluation nuclei of a batch absent from training: any training category (the encoders ignore covariates)
        b = (rna if rna is not None else atac).obs['batch'].astype(str).values if batch is None else np.asarray(batch, dtype=str)
        obs['batch'] = pd.Categorical(np.where(np.isin(b, BATCHES_ALL), b, BATCHES_ALL[0]), categories=BATCHES_ALL)
    var = pd.DataFrame({'modality': ['Gene Expression'] * len(genes) + ['Peaks'] * len(peaks)}, index=list(genes) + list(peaks))
    return ad.AnnData(X=sp.hstack([Xr, Xa]).tocsr().astype(np.float32), obs=obs, var=var)


def setup(a):
    scvi.model.MULTIVI.setup_anndata(a, batch_key='modality', categorical_covariate_keys=COVS)
    return a


with rec.phase('train'):
    train = ad.concat([mosaic(ref_rna, ref_atac, 'paired', ref_rna.obs['dataset'].values),
                       mosaic(rna=tr['rna'], modality='expression'), mosaic(atac=tr['atac'], modality='accessibility')])
    for c, cats in [('modality', MODALITIES), ('dataset', DATASETS_ALL)] + ([('batch', BATCHES_ALL)] if args.batch_key else []):
        train.obs[c] = pd.Categorical(train.obs[c].astype(str), categories=cats)
    setup(train)
    model = scvi.model.MULTIVI(train, n_genes=len(genes), n_regions=len(peaks))
    model.train(**({'max_epochs': args.max_epochs} if args.max_epochs else {}))


def registry_mapping(manager, key):
    return list(manager.get_state_registry(key).categorical_mapping)

with rec.phase('embed'):
    lat = {}
    for m, modality in [('rna', 'expression'), ('atac', 'accessibility')]:
        q = setup(mosaic(**{m: ev[m]}, modality=modality))
        lat[m] = model.get_latent_representation(adata=q, modality=modality)
        ## same category codes as in training (the registry of the query is built from its own, identically ordered, categories)
        assert registry_mapping(model.get_anndata_manager(q, required=True), 'batch') == registry_mapping(model.adata_manager, 'batch')
    save_native(args.outdir, args.target, ev, lat['rna'], lat['atac'])

history = model.history.get('elbo_validation')
write_json(os.path.join(args.outdir, 'info.json'), {
    'method': 'multiVI', 'mode': 'inductive', 'scvi_tools': scvi.__version__, 'references': refs, 'n_ref_per_dataset': args.n_ref,
    'training': 'mosaic: paired references + target RNA-only + target ATAC-only nuclei; batch_key=modality, dataset covariate; MULTIVI.train() defaults',
    'batch_correction': f'categorical covariate {args.batch_key} (references: donor)' if args.batch_key else None,
    'epochs_trained': int(len(history)) if history is not None else None, 'n_genes': int(len(genes)), 'n_peaks': int(len(peaks)),
    'n_cells': {k: int(v) for k, v in train.obs['modality'].value_counts().items()},
    'embedding': 'modality-specific latent means (expression / accessibility)'})
rec.write(n_train=int(train.n_obs))
print('done', flush=True)
