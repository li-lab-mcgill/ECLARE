"""
Quick read-out of the student batch-correction pilot (Theme H): per target (rep 0), the base student vs its batch-correction variants:
1-FOSCTTM, modality iLISI, NMI, ARI (evaluate_latents metrics_summary.json) and within-cell-type donor / batch mixing (donor_mixing.mixing:
scaled kNN iLISI and kBET of the batch label within modality and cell type; training batch key: donor, MDD techbatch).
  python pilot_summary.py [--base p0+mmd10+mid+otfused+fraw] [--method eclare] [--root $OUTPATH/student_regime] [--inputs_dir ...]
"""
import os
import sys
import glob
import json
from argparse import ArgumentParser
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'students'))
from io_utils import native_splits, batch_labels, resolve_batch_key, OUTPATH, INPUTS_DIR
from donor_mixing import mixing

import numpy as np
import pandas as pd


def main():
    p = ArgumentParser()
    p.add_argument('--base', default='p0+mmd10+mid+otfused+fraw')
    p.add_argument('--method', default='eclare')
    p.add_argument('--root', default=os.path.join(OUTPATH, 'student_regime'))
    p.add_argument('--inputs_dir', default=INPUTS_DIR)
    p.add_argument('--rep', type=int, default=0)
    a = p.parse_args()
    dirs = [os.path.join(a.root, f'{a.method}_{a.base}')] + sorted(glob.glob(os.path.join(a.root, f'{a.method}_{a.base}+b*')))
    dirs = [d for d in dirs if not d.endswith('__drop')]
    rows = []
    for d in dirs:
        cfg = os.path.basename(d)[len(a.method) + len(a.base) + 2:] or 'base'
        for leaf in sorted(glob.glob(os.path.join(d, '*', '*', str(a.rep)))):
            if not os.path.exists(os.path.join(leaf, 'done')):
                continue
            T, src = leaf.split(os.sep)[-3], leaf.split(os.sep)[-2]
            m = json.load(open(os.path.join(leaf, 'metrics_summary.json')))['target']
            r = {'target': T, 'source': src, 'config': cfg, '1-FOSCTTM': 1 - m['foscttm_score'] if m.get('foscttm_score') is not None else np.nan,
                 'iLISI_mod': m['ilisis'], 'NMI': m['nmi'], 'ARI': m['ari']}
            z = np.load(os.path.join(leaf, 'latents_target_eval.npz'), allow_pickle=True)
            _, ev, meta = native_splits(T, a.rep, a.inputs_dir)
            key = resolve_batch_key(T, 'auto', a.inputs_dir)
            for mod in ['rna', 'atac']:
                bc = (z['atac_barcodes'] if (mod == 'atac' and 'atac_barcodes' in z.files) else z['barcodes']).astype(str)
                lab = batch_labels(T, mod, a.inputs_dir).loc[bc, key].values
                ct = meta[mod].loc[bc, 'cell_type'].astype(str).values
                mx = mixing(np.asarray(z[mod], dtype=np.float32), lab, ct)
                r[f'{key}_iLISI_{mod}'] = mx['donor_ilisi']; r[f'{key}_kBET_{mod}'] = mx['donor_kbet']
            rows.append(r)
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    for T, g in df.groupby('target'):
        print(f'== {T}')
        print(g.drop(columns=['target']).groupby(['config']).mean(numeric_only=True).dropna(axis=1, how='all').round(3).to_string())
    df.to_csv(os.path.join(a.root, f'pilot_batch_{a.method}_{a.base}.csv'), index=False)


if __name__ == '__main__':
    main()
