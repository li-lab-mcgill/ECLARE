"""
Cross-modal cell-type agreement over the lambda sweep (canvas note 2026-11-22: is the extra modality mixing at lambda = 0 correct mixing?).
For each leaf: every nucleus's 15 nearest neighbours (cosine) among the other modality's evaluation nuclei, majority cell type == own cell
type; mean of RNA->ATAC and ATAC->RNA. ECLARE (LOSO consensus) and KD-CLIP, both training families, paired targets and MDD.
  python lambda_xct.py -> $OUTPATH/student_regime/figures/lambda_xct.csv
"""
import os
import sys
import glob

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import pandas as pd
from io_utils import native_splits
from summarize_fig2_candidates import SR

K = 15


def xacc(zr, za, yr, ya):
    zr = zr / np.linalg.norm(zr, axis=1, keepdims=True).clip(1e-8); za = za / np.linalg.norm(za, axis=1, keepdims=True).clip(1e-8)
    cats, codes = np.unique(np.concatenate([yr, ya]), return_inverse=True)
    cr, ca = codes[:len(yr)], codes[len(yr):]
    acc = []
    for q, r, cq, cref in [(za, zr, ca, cr), (zr, za, cr, ca)]:
        nn = np.argpartition(-(q @ r.T), K, axis=1)[:, :K]
        votes = np.zeros((len(q), len(cats)), dtype=np.int32)
        np.add.at(votes, (np.repeat(np.arange(len(q)), K), cref[nn].ravel()), 1)
        acc.append((votes.argmax(1) == cq).mean())
    return float(np.mean(acc))


def main():
    meta_cache, rows = {}, []
    stems = [(m, F, f'{m}_{F}' + ('+otfused+fraw+wloso' if m == 'eclare' else '')) for m in ['eclare', 'kdclip']
             for F in ['p0+mmd10+mid', 'clean+mmd10+mid']]
    for model, F, stem in stems:
        for lam in ['0', '0.1', '0.25', '0.5', '1']:
            d = stem if lam == '0.1' else f'{stem}+lam{lam}'
            for f in sorted(glob.glob(os.path.join(SR, d, '*', '*', '*', 'latents_target_eval.npz'))):
                p = f.split(os.sep); t, src, rep = p[-4], p[-3], int(p[-2])
                if model == 'kdclip' and rep != 0 and t != 'MDD':  # paired KD-CLIP sweep = replicate 0; MDD = replicates 0-2
                    continue
                if (t, rep) not in meta_cache:
                    meta_cache[(t, rep)] = native_splits(t, rep)[2]
                meta = meta_cache[(t, rep)]
                z = np.load(f, allow_pickle=True)
                br = z['barcodes'].astype(str); ba = (z['atac_barcodes'] if 'atac_barcodes' in z.files else z['barcodes']).astype(str)
                yr = meta['rna'].loc[br, 'cell_type'].astype(str).values; ya = meta['atac'].loc[ba, 'cell_type'].astype(str).values
                rows.append(dict(model=model, family=F, lam=lam, target=t, source=src, rep=rep, xct=xacc(z['rna'], z['atac'], yr, ya)))
        print(model, F, 'done', flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(SR, 'figures', 'lambda_xct.csv'), index=False)
    df['scope'] = np.where(df.target == 'MDD', 'MDD', 'paired')
    pt = df.groupby(['model', 'family', 'scope', 'lam', 'target'])['xct'].mean().reset_index()
    print(pt.groupby(['model', 'family', 'scope', 'lam'])['xct'].agg(['mean', 'sem', 'count']).round(3).to_string())


if __name__ == '__main__':
    main()
