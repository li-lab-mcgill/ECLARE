"""
Native MDD benchmark: re-embedding of the published Fig. 2c models (January 2025) on the MDD evaluation nuclei of a replicate (eclare_env).
  --model eclare   outputs/eclare_mdd_19154717/mdd/<rep>/student_model.pt            (ECLARE, 4 brain teachers)
  --model kdclip   outputs/kd_clip_mdd_20091454/mdd/<source, old name>/<rep>/student_model.pt  (KD-CLIP, one teacher)
  --model clip     outputs/clip_mdd_15155920/mdd/<source, old name>/<rep>/model.pt   (CLIP teacher, zero-shot on MDD)
Inputs: the unchanged files the models were trained/validated on (mdd_data/{rna,atac}_<genes_by_peaks_str>[_aligned_source_<S>].h5ad,
already preprocessed by ECLARE's setup functions), rows selected by barcode. Encoder: the published architecture, rebuilt from the
checkpoint (rna_to_core / atac_to_core: Linear -> ReLU -> Dropout blocks, eval mode; v1.0 models.CLIP.forward(task='align')), then
L2-normalized, as in the published validation (weighted_ensemble_learning.py). The evaluation nuclei are 5000 RNA + 5000 ATAC nuclei drawn
from the students' validation nuclei (prepare_native.py), so they were never used to train the students.
"""
import os
import sys
import re
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from io_utils import native_splits, save_latents, write_json, RunRecorder, OUTPATH, DATAPATH, INPUTS_DIR

from argparse import ArgumentParser
import numpy as np
import pandas as pd
import h5py
import scipy.sparse as sp
import torch

OLD_NAMES = {'PFC_Zhu': 'roussos', 'DLPFC_Ma': 'human_dlpfc', 'DLPFC_Anderson': 'AD_Anderson_et_al', 'Midbrain_Adams': 'PD_Adams_et_al'}
CKPT = {'eclare': os.path.join(OUTPATH, 'eclare_mdd_19154717', 'mdd', '{rep}', 'student_model.pt'),
        'kdclip': os.path.join(OUTPATH, 'kd_clip_mdd_20091454', 'mdd', '{old}', '{rep}', 'student_model.pt'),
        'clip': os.path.join(OUTPATH, 'clip_mdd_15155920', 'mdd', '{old}', '{rep}', 'model.pt')}

parser = ArgumentParser()
parser.add_argument('--model', required=True, choices=list(CKPT))
parser.add_argument('--target', default='MDD', choices=['MDD'])
parser.add_argument('--source', default=None, help='teacher dataset (kdclip, clip)')
parser.add_argument('--rep', type=int, required=True)
parser.add_argument('--outdir', required=True)
parser.add_argument('--inputs_dir', default=INPUTS_DIR)
parser.add_argument('--inference_dropout', action='store_true', help='dropout active when embedding (published validation protocol); '
                    'dropout-free latents are also saved (*_nodropout.npz)')
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)
mdd_dir = os.path.join(DATAPATH, 'mdd_data')

path = CKPT[args.model].format(rep=args.rep, old=OLD_NAMES.get(args.source))
ck = torch.load(path, map_location='cpu', weights_only=False)
gbp = ck['args'].genes_by_peaks_str
suffix = '' if args.model != 'clip' else f'_aligned_source_{args.source}'
files = {m: os.path.join(mdd_dir, f'{m}_{gbp}{suffix}.h5ad') for m in ['rna', 'atac']}
sd = ck['model_state_dict']


th = ck.get('tuned_hyperparameters') if isinstance(ck.get('tuned_hyperparameters'), dict) else {}
DROPOUT_P = float(th.get('params_dropout_p', 0.3))  # CLARE models.CLIP default (no tuned value in the published checkpoints)


def encoder(prefix, dropout=False):
    """published encoder: Sequential(Linear, ReLU, Dropout)*L; Dropout is the identity unless dropout=True (training-mode dropout)"""
    idx = sorted({int(m.group(1)) for k in sd for m in [re.match(rf'{prefix}\.(\d+)\.weight$', k)] if m})
    layers = []
    for i in idx:
        lin = torch.nn.Linear(sd[f'{prefix}.{i}.weight'].shape[1], sd[f'{prefix}.{i}.weight'].shape[0])
        lin.weight.data, lin.bias.data = sd[f'{prefix}.{i}.weight'].float(), sd[f'{prefix}.{i}.bias'].float()
        layers += [lin, torch.nn.ReLU()] + ([torch.nn.Dropout(DROPOUT_P)] if dropout else [])
    enc = torch.nn.Sequential(*layers).eval()
    if dropout:
        enc.train()  # only Dropout modules depend on the mode
    return enc, len(idx)


def read_rows(path, barcodes):
    """X rows of the given barcodes (in that order) from an h5ad file with CSR X, read in chunks"""
    with h5py.File(path, 'r') as f:
        obs = f['obs']; key = obs.attrs['_index']
        names = pd.Index([b.decode() if isinstance(b, bytes) else str(b) for b in obs[key][:]])
        X = f['X']
        assert X.attrs.get('encoding-type', 'csr_matrix') == 'csr_matrix'
        pos = names.get_indexer(pd.Index(barcodes))
        missing = int((pos < 0).sum())
        keep = pos >= 0
        rows = pos[keep]; order = np.argsort(rows); rows_sorted = rows[order]
        indptr = X['indptr'][:]
        out = []
        for s in range(0, len(rows_sorted), 2000):
            r = rows_sorted[s:s + 2000]
            lo, hi = indptr[r[0]], indptr[r[-1] + 1]
            block = sp.csr_matrix((X['data'][lo:hi], X['indices'][lo:hi], indptr[r[0]:r[-1] + 2] - lo), shape=(r[-1] - r[0] + 1, X.attrs['shape'][1]))
            out.append(block[r - r[0]])
        M = sp.vstack(out).tocsr()
        M = M[np.argsort(order)]  # back to the order of the requested barcodes
        n_vars = X.attrs['shape'][1]
    return M, np.asarray(barcodes)[keep], missing, n_vars


with rec.phase('embed'):
    _, evals, _ = native_splits('MDD', args.rep, args.inputs_dir)
    lat, lat_nd, bcs, info = {}, {}, {}, {}
    for k, (m, prefix) in enumerate([('rna', 'rna_to_core'), ('atac', 'atac_to_core')]):
        X, kept, missing, n_vars = read_rows(files[m], list(evals[m]))
        for dropout in ([True, False] if args.inference_dropout else [False]):
            enc, n_layers = encoder(prefix, dropout)
            assert enc[0].in_features == n_vars, f'{files[m]}: {n_vars} features, model expects {enc[0].in_features}'
            torch.manual_seed(args.rep + 17 * k)
            with torch.no_grad():
                Z = np.vstack([enc(torch.from_numpy(X[i:i + 2048].toarray().astype(np.float32))).numpy() for i in range(0, X.shape[0], 2048)])
            Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
            (lat if dropout == args.inference_dropout else lat_nd)[m] = Z
        bcs[m] = kept
        info[m] = {'file': files[m], 'n_eval': int(len(evals[m])), 'missing_in_file': missing, 'n_features': int(n_vars), 'n_layers': n_layers}
    assert info['rna']['missing_in_file'] == 0 and info['atac']['missing_in_file'] == 0, f'evaluation nuclei missing from the model inputs: {info}'
    save_latents(args.outdir, 'target_eval', lat['rna'], lat['atac'], bcs['rna'], atac_barcodes=bcs['atac'])
    if lat_nd:
        save_latents(args.outdir, 'target_eval_nodropout', lat_nd['rna'], lat_nd['atac'], bcs['rna'], atac_barcodes=bcs['atac'])

write_json(os.path.join(args.outdir, 'info.json'), {
    'method': {'eclare': 'ECLARE (published, Fig. 2c)', 'kdclip': 'KD-CLIP (published, Fig. 2c)', 'clip': 'CLIP (published teacher, zero-shot)'}[args.model],
    'mode': 'published model, re-embedded', 'checkpoint': path, 'genes_by_peaks_str': gbp, 'inputs': info,
    'checkpoint_mtime': os.path.getmtime(path), 'input_mtimes': {m: os.path.getmtime(files[m]) for m in files},
    'embedding': 'encoder output, L2-normalized; ' + (f'dropout active (p={DROPOUT_P}, seeded), as the published validation' if args.inference_dropout else 'dropout off')})
rec.write()
print('done', flush=True)
