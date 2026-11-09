"""
Zero-shot benchmark: the published CLIP models of Fig. 2a (job clip_15122421, CLARE code), re-scored on the shared evaluation nuclei
(eclare_env, CPU). No retraining: each replicate's saved model (model.pt) embeds the target evaluation nuclei of the same replicate from
the aligned, processed target files it was trained against. In the 'align' task the CLARE model (skip_rna, 1 layer) is
  latent = ReLU(W x + b)  (rna_to_core / atac_to_core; dropout off at inference),
which is checked against the model's own saved source validation latents (latents_valid_epoch_099.npz) before anything is written.
Source in-distribution nuclei: 5000 of CLIP's own validation nuclei (its training split differs from the shared splits).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from io_utils import common_argparser, load_split, save_latents, write_json, RunRecorder, DATAPATH, OUTPATH, REPLICATE_SEEDS, LABEL_COL

import numpy as np
import torch
import anndata as ad
import scipy.sparse as sp

OLD_NAMES = {'DLPFC_Anderson': 'AD_Anderson_et_al', 'Midbrain_Adams': 'PD_Adams_et_al', 'DLPFC_Ma': 'human_dlpfc', 'PFC_Zhu': 'roussos'}

parser = common_argparser('CLIP (published Fig. 2a models) re-embedding')
parser.add_argument('--clip_job', default='clip_15122421')
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)

ckpt_dir = os.path.join(OUTPATH, args.clip_job, OLD_NAMES[args.target], OLD_NAMES[args.source], str(args.rep))
ckpt = torch.load(os.path.join(ckpt_dir, 'model.pt'), map_location='cpu', weights_only=False)
sd, gbp = ckpt['model_state_dict'], ckpt['args'].genes_by_peaks_str
W = {m: (sd[f'{m}_to_core.0.weight'].numpy(), sd[f'{m}_to_core.0.bias'].numpy()) for m in ['rna', 'atac']}
assert set(k.split('.')[0] for k in sd if 'to_core' in k) == {'rna_to_core', 'atac_to_core'} and 'rna_to_core.3.weight' not in sd, 'unexpected CLIP architecture'

def embed(X, modality):
    w, b = W[modality]
    X = X.toarray() if sp.issparse(X) else np.asarray(X)
    return np.maximum(X.astype(np.float32) @ w.T + b, 0)

def aligned(dataset, role, other):
    return {m: ad.read_h5ad(os.path.join(DATAPATH, dataset, f'{m}_{gbp}_aligned_{role}_{other}.h5ad')) for m in ['rna', 'atac']}

with rec.phase('embed'):
    ## source validation nuclei of this CLIP model: check the re-implemented forward pass against its saved latents. These were written in
    ## the order of CLARE's validation loader (StratifiedBatchSampler: StratifiedKFold(n_splits=int(n/batch_size), shuffle=False) over cell
    ## types) and L2-normalized, so compare per-nucleus cosine similarity in that order.
    from sklearn.model_selection import StratifiedKFold
    src = aligned(args.source, 'target', args.target)
    valid_idx = np.asarray(ckpt['rna_valid_idx'])
    assert (np.asarray(ckpt['atac_valid_idx']) == valid_idx).all()
    saved = np.load(os.path.join(ckpt_dir, 'latents_valid_epoch_099.npz'), allow_pickle=True)
    ct = src['rna'].obs[LABEL_COL[args.source]].values[valid_idx]  # cell_group of CLARE's setup functions
    n_splits = int(len(valid_idx) / ckpt['args'].batch_size)
    order = np.hstack([te for _, te in StratifiedKFold(n_splits=n_splits, shuffle=False).split(np.zeros(len(valid_idx)), ct)]) if n_splits > 1 else np.arange(len(valid_idx))
    exact = len(order) == len(saved['rna_celltypes']) and (ct[order] == saved['rna_celltypes']).all()
    check, check_mode = {}, 'same nuclei (reproduced loader order)' if exact else 'best-matching nucleus (loader order not reproducible)'
    unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    for m in ['rna', 'atac']:
        e = embed(src[m].X[valid_idx[order] if exact else valid_idx], m)
        s = saved[m]
        keep_s, keep_e = np.linalg.norm(s, axis=1) > 0, np.linalg.norm(e, axis=1) > 0
        if exact:
            ok = keep_s & keep_e
            check[m] = float(np.median((unit(e[ok]) * unit(s[ok])).sum(1)))
        else:  # order-free: cosine of each saved latent with its best match among the re-embedded validation nuclei
            E = unit(e[keep_e]).astype(np.float32)
            best = np.concatenate([(unit(s[keep_s][i:i + 2000]).astype(np.float32) @ E.T).max(1) for i in range(0, keep_s.sum(), 2000)])
            check[m] = float(np.median(best))
    print(f'median cosine(re-embedded, saved) on CLIP source validation nuclei [{check_mode}]:', check, flush=True)
    assert min(check.values()) > 0.99, f'forward pass does not reproduce saved latents: {check}'
    rng = np.random.default_rng(REPLICATE_SEEDS[args.rep])
    sub = np.sort(rng.choice(valid_idx, 5000, replace=False))
    save_latents(args.outdir, 'source_heldout', embed(src['rna'].X[sub], 'rna'), embed(src['atac'].X[sub], 'atac'), src['rna'].obs_names[sub].astype(str))

    ## target evaluation nuclei (shared split)
    tgt = aligned(args.target, 'source', args.source)
    _, eval_barcodes, _ = load_split(args.target, args.rep, args.inputs_dir)
    for m in ['rna', 'atac']:
        tgt[m].obs_names = tgt[m].obs_names.astype(str)
        assert W[m][0].shape[1] == tgt[m].n_vars, f'{m}: model expects {W[m][0].shape[1]} features, aligned target file has {tgt[m].n_vars}'
    rna_q, atac_q = tgt['rna'][eval_barcodes], tgt['atac'][eval_barcodes]
    save_latents(args.outdir, 'target_eval', embed(rna_q.X, 'rna'), embed(atac_q.X, 'atac'), rna_q.obs_names)

write_json(os.path.join(args.outdir, 'info.json'), {
    'method': 'CLIP (published Fig. 2a models, re-embedded)', 'checkpoint': ckpt_dir, 'genes_by_peaks_str': gbp,
    'forward_check_median_cosine_vs_saved_latents': check,'source_heldout': '5000 of the model\'s own validation nuclei', 'latent_dim': int(W['rna'][0].shape[0])})
rec.write()
print('done', flush=True)
