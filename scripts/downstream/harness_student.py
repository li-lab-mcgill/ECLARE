"""
Harness students (benchmark_zeroshot/students/student_native.py --save_model) in the downstream analyses (user request 2026-11-24: one model
family for the benchmarks and the downstream figures, instead of separately trained package students).

A harness student carries its own preprocessing (EclarePrep fitted on its target training nuclei) and expects raw counts of the target
features. embed_all() embeds every nucleus of the target from the harness raw cache ($ZS_INPUTS/raw/<target>_{rna,atac}.h5ad; MDD: all
156,911 RNA and 201,456 ATAC nuclei, barcodes identical to mdd_data/*_17563_by_100000.h5ad) in inference mode (dropout off) and stores the
L2-normalised latents next to the model (<leaf>/latents_all_nuclei.npz). The downstream pipelines then look the nuclei up by barcode
(common.load_student('harness:<leaf>') / common.embed), so the pipelines themselves are unchanged.
  python harness_student.py <leaf> [<leaf> ...] [--target MDD] [--device cuda]
"""
import os
import sys
from argparse import ArgumentParser

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(os.path.dirname(HERE), 'benchmark_zeroshot')
LATENTS = 'latents_all_nuclei.npz'


def zs_inputs():
    return os.environ.get('ZS_INPUTS', os.path.join(os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs'), 'zeroshot_inputs'))


def load_model(leaf, device='cpu'):
    """(eclare.models.CLIP in eval mode, EclarePrep, checkpoint dict) of a harness student leaf"""
    sys.path.insert(0, os.path.join(BENCH, 'clip'))
    from clip_prep import EclarePrep
    from eclare.models import CLIP
    ck = torch.load(os.path.join(leaf, 'student.pt'), map_location='cpu', weights_only=False)
    model = CLIP(n_peaks=ck['n_peaks'], n_genes=ck['n_genes'], **ck['params'])
    model.load_state_dict(ck['state_dict'])
    return model.to(device).eval(), (None if ck.get('prep') is None else EclarePrep.from_state(ck['prep'])), ck


@torch.no_grad()
def embed_all(leaf, target=None, device='cpu', chunk=20000):
    """embed every target nucleus of the harness raw cache; writes <leaf>/latents_all_nuclei.npz (rna, atac, rna_barcodes, atac_barcodes)"""
    import anndata as ad
    import pandas as pd
    model, prep, ck = load_model(leaf, device)
    target = target or ck['target']
    out = {}
    if ck.get('package_inputs'):  # student trained on the package feature files (student_native.py --package_inputs): embed from them as stored
        datapath = os.environ.get('DATAPATH', '/home/mcb/users/dmannk/scMultiCLIP/data')
        for m, mod in [('rna', 0), ('atac', 1)]:
            a = ad.read_h5ad(os.path.join(datapath, target, f"{m}_{ck['package_inputs']['student_features']}.h5ad"), backed='r')
            assert list(a.var_names.astype(str)) == list(ck['genes' if m == 'rna' else 'peaks'])
            Z = []
            for i in range(0, a.n_obs, chunk):
                X = a.X[i:i + chunk]
                for j in range(0, X.shape[0], 4096):
                    xb = torch.from_numpy(X[j:j + 4096].toarray()).float().to(device)
                    Z.append(torch.nn.functional.normalize(model(xb, modality=mod)[0], p=2, dim=1).cpu().numpy().astype(np.float32))
            out[m] = np.vstack(Z); out[f'{m}_barcodes'] = np.asarray(a.obs_names.astype(str))
            a.file.close()
        np.savez_compressed(os.path.join(leaf, LATENTS), **out)
        return out
    for m, feats, mod in [('rna', ck['genes'], 0), ('atac', ck['peaks'], 1)]:
        a = ad.read_h5ad(os.path.join(zs_inputs(), 'raw', f'{target}_{m}.h5ad'), backed='r')
        names = pd.Index(a.var_names.astype(str))
        cols = names.get_indexer(pd.Index(feats))
        assert (cols >= 0).all(), f'{m}: {int((cols < 0).sum())} student features missing from the raw cache'
        Z = []
        for i in range(0, a.n_obs, chunk):
            X = a.X[i:i + chunk]
            X = X[:, cols] if not np.array_equal(cols, np.arange(len(names))) else X
            Xp = prep.rna(X) if m == 'rna' else prep.atac(X)
            for j in range(0, Xp.shape[0], 4096):
                xb = torch.from_numpy(Xp[j:j + 4096].toarray()).float().to(device)
                Z.append(torch.nn.functional.normalize(model(xb, modality=mod)[0], p=2, dim=1).cpu().numpy().astype(np.float32))
        out[m] = np.vstack(Z); out[f'{m}_barcodes'] = np.asarray(a.obs_names.astype(str))
        a.file.close()
    np.savez_compressed(os.path.join(leaf, LATENTS), **out)
    return out


class LatentTable:
    """precomputed latents of every target nucleus of a harness student, looked up by barcode (deterministic: dropout off)"""
    def __init__(self, leaf):
        self.leaf = leaf
        path = os.path.join(leaf, LATENTS)
        if not os.path.exists(path):
            embed_all(leaf)
        d = np.load(path, allow_pickle=True)
        self.Z = {0: d['rna'], 1: d['atac']}
        self.index = {0: {b: i for i, b in enumerate(d['rna_barcodes'])}, 1: {b: i for i, b in enumerate(d['atac_barcodes'])}}

    def lookup(self, barcodes, modality):
        idx = [self.index[modality].get(str(b), -1) for b in barcodes]
        missing = sum(i < 0 for i in idx)
        assert not missing, f'{missing} of {len(idx)} nuclei not in {self.leaf}/{LATENTS}'
        return torch.from_numpy(self.Z[modality][idx])


def main():
    p = ArgumentParser()
    p.add_argument('leaves', nargs='+')
    p.add_argument('--target', default=None)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    for leaf in a.leaves:
        o = embed_all(leaf, a.target, a.device)
        print(leaf, {k: v.shape for k, v in o.items()}, flush=True)


if __name__ == '__main__':
    main()
