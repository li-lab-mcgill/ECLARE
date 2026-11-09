"""
Central evaluation of the zero-shot benchmark (eclare_env): every method's latents are scored by the same code, on the same nuclei.
For a leaf <method_dir>/<target>/<source>/<rep>, reads latents_{target_eval,source_heldout}.npz (rows: paired RNA/ATAC nuclei),
checks barcodes against the shared splits, computes eclare.eval_utils.align_metrics (as for the original Fig. 2a CSVs) and writes
  <method>_metrics_target_valid.csv   zero-shot metrics on the 5000 target evaluation nuclei of replicate <rep>
  <method>_metrics_source_valid.csv   in-distribution metrics on 5000 held-out source nuclei
in the format read by eclare.post_hoc_utils.get_metrics, then a 'done' marker.
  python evaluate_latents.py --leaf DIR --method NAME [--any_source_heldout]
"""
import os
import sys
from argparse import ArgumentParser

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from io_utils import INPUTS_DIR, load_split, native_splits, write_json

import numpy as np
import pandas as pd
import torch

import scib041_shim
scib041_shim.patch()  # score exactly as the published Fig. 2a CSVs (scib-metrics 0.4.1 behaviour), see scib041_shim.py
from eclare.eval_utils import align_metrics


def score(rna, atac, celltypes, atac_celltypes=None):
    """paired rows (FOSCTTM computed) unless atac_celltypes is given (unpaired nuclei, e.g. MDD: iLISI, NMI, ARI, ASW only)"""
    paired = atac_celltypes is None
    out = align_metrics(None, torch.from_numpy(np.asarray(rna, dtype=np.float32)), np.asarray(celltypes),
                        torch.from_numpy(np.asarray(atac, dtype=np.float32)), np.asarray(celltypes if paired else atac_celltypes), paired=paired, is_latents=True)
    ilisis, asw_ct, nmi, ari, _, foscttm, rank_score, acc, acc_top5, *_rest = out
    foscttm_ct = out[11]
    as_float = lambda x: float('nan') if x is None else (float(np.asarray(x).item()) if np.size(x) == 1 else float('nan'))
    return pd.Series({
        'ilisis': as_float(ilisis), 'clisis': as_float(asw_ct), 'nmi': as_float(nmi), 'ari': as_float(ari),
        'foscttm_score': as_float(foscttm), 'foscttm_score_ct': str(foscttm_ct.to_dict()) if foscttm_ct is not None else '', 'rank_score': as_float(rank_score),
        'top1_accuracy': as_float(acc), 'top5_accuracy': as_float(acc_top5), 'n_nuclei': float(len(celltypes)), 'latent_dim': float(np.asarray(rna).shape[1]),
    })


def read_latents(latents_path):
    """latents_<part>.npz (python runners) or latents_<part>.h5 (R runners; matrices may be stored transposed)"""
    if os.path.exists(latents_path):
        z = np.load(latents_path, allow_pickle=False)
        if 'atac_barcodes' in z.files:  # unpaired nuclei
            return z['rna'], z['atac'], z['barcodes'].astype(str), z['atac_barcodes'].astype(str)
        return z['rna'], z['atac'], z['barcodes'].astype(str)
    import h5py
    with h5py.File(latents_path.replace('.npz', '.h5'), 'r') as f:
        barcodes = np.array([b.decode() if isinstance(b, bytes) else str(b) for b in f['barcodes'][()]])
        rna, atac = f['rna'][()], f['atac'][()]
    if rna.shape[0] != len(barcodes) and rna.shape[1] == len(barcodes):
        rna, atac = rna.T, atac.T
    return rna, atac, barcodes


def check_native(latents_path, target, rep, inputs_dir):
    """native-protocol leaves: target evaluation nuclei only (paired targets: paired rows; MDD: separate RNA and ATAC nuclei)"""
    z = read_latents(latents_path)
    _, evals, meta = native_splits(target, rep, inputs_dir)
    rna, atac, rna_bc = z[0], z[1], z[2]
    atac_bc = z[3] if len(z) == 4 else rna_bc
    assert np.isfinite(rna).all() and np.isfinite(atac).all(), f'{latents_path}: non-finite latents'
    assert set(rna_bc) == set(evals['rna']) and len(set(rna_bc)) == len(rna_bc), f'{latents_path}: RNA barcodes differ from the evaluation set'
    assert set(atac_bc) == set(evals['atac']) and len(set(atac_bc)) == len(atac_bc), f'{latents_path}: ATAC barcodes differ from the evaluation set'
    if target == 'MDD':
        return rna, atac, meta['rna'].loc[rna_bc, 'cell_type'].values, meta['atac'].loc[atac_bc, 'cell_type'].values
    assert (rna_bc == atac_bc).all(), f'{latents_path}: RNA and ATAC rows are not paired'
    return rna, atac, meta['rna'].loc[rna_bc, 'cell_type'].values, None


def check_and_label(latents_path, dataset, rep, inputs_dir, require_heldout=True):
    rna, atac, barcodes = read_latents(latents_path)
    assert rna.shape == atac.shape and rna.shape[0] == len(barcodes), f'{latents_path}: shapes {rna.shape} {atac.shape} {len(barcodes)}'
    assert len(set(barcodes)) == len(barcodes), f'{latents_path}: duplicated barcodes'
    assert np.isfinite(rna).all() and np.isfinite(atac).all(), f'{latents_path}: non-finite latents'
    _, heldout, meta = load_split(dataset, rep, inputs_dir)
    if require_heldout:
        assert set(barcodes) == set(heldout), f'{latents_path}: barcodes differ from the shared held-out set of {dataset} rep{rep}'
    else:
        assert pd.Index(barcodes).isin(meta.index).all(), f'{latents_path}: barcodes not in {dataset}'
    return rna, atac, meta.loc[barcodes, 'cell_type'].values


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--leaf', required=True)
    parser.add_argument('--method', required=True)
    parser.add_argument('--inputs_dir', default=INPUTS_DIR)
    parser.add_argument('--any_source_heldout', action='store_true', help='source held-out nuclei need not be the shared split (CLIP: its own validation nuclei)')
    parser.add_argument('--native', action='store_true', help='native-protocol leaf: target evaluation nuclei only')
    args = parser.parse_args()

    rep = int(os.path.basename(os.path.normpath(args.leaf)))
    source = os.path.basename(os.path.dirname(os.path.normpath(args.leaf)))
    target = os.path.basename(os.path.dirname(os.path.dirname(os.path.normpath(args.leaf))))

    summary = {}
    if args.native:
        rna, atac, ct_rna, ct_atac = check_native(os.path.join(args.leaf, 'latents_target_eval.npz'), target, rep, args.inputs_dir)
        metrics = score(rna, atac, ct_rna, ct_atac)
        metrics.to_csv(os.path.join(args.leaf, f'{args.method}_metrics_target_valid.csv'))
        summary['target'] = {k: v for k, v in metrics.items() if k != 'foscttm_score_ct'}
        print(f'{args.method} native {target} ({source}) rep{rep}: 1-FOSCTTM={1 - metrics.foscttm_score:.3f} iLISI={metrics.ilisis:.3f} NMI={metrics.nmi:.3f} ARI={metrics.ari:.3f} ASW={metrics.clisis:.3f}', flush=True)
        write_json(os.path.join(args.leaf, 'metrics_summary.json'), summary)
        open(os.path.join(args.leaf, 'done'), 'w').close()
        sys.exit(0)
    for part, dataset, kind, require in [('target_eval', target, 'target', True), ('source_heldout', source, 'source', not args.any_source_heldout)]:
        rna, atac, celltypes = check_and_label(os.path.join(args.leaf, f'latents_{part}.npz'), dataset, rep, args.inputs_dir, require_heldout=require)
        metrics = score(rna, atac, celltypes)
        metrics.to_csv(os.path.join(args.leaf, f'{args.method}_metrics_{kind}_valid.csv'))
        summary[kind] = {k: v for k, v in metrics.items() if k != 'foscttm_score_ct'}
        print(f'{args.method} {source}->{target} rep{rep} {kind}: 1-FOSCTTM={1 - metrics.foscttm_score:.3f} iLISI={metrics.ilisis:.3f} NMI={metrics.nmi:.3f} ARI={metrics.ari:.3f} ASW={metrics.clisis:.3f}', flush=True)

    write_json(os.path.join(args.leaf, 'metrics_summary.json'), summary)
    open(os.path.join(args.leaf, 'done'), 'w').close()
