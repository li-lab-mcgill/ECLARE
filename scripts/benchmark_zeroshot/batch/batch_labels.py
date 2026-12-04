"""
Batch labels of the harness targets (Theme H: R1.m1, R2.6), one CSV per target and modality (index = the raw file's barcode):
  $ZS_INPUTS/batch_labels/<target>_<modality>.csv
  paired targets   donor (the only batch information: one multiome library per donor / sample)
  MDD RNA          donor, techbatch (= 'Batch', 12 sequencing batches, sex-specific), chemistry (10x v2 / v3), sequencing (HiSeq / Nova / BGI)
  MDD ATAC         donor, techbatch (= 'batch', 11 sequencing batches), sample (42 libraries of 2 donors each)
MDD technical labels are read from the 2025-01 MDD files ($DATAPATH/mdd_data/{rna,atac}_17563_by_100000.h5ad; same barcodes as the
harness raw files, donor identical to OriginalSub / BrainID).
  python batch_labels.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from io_utils import raw_path, DATASETS, INPUTS_DIR

import pandas as pd
import anndata as ad

DATAPATH = os.environ.get('DATAPATH', '/home/mcb/users/dmannk/scMultiCLIP/data')
MDD_COLS = {'rna': {'Batch': 'techbatch', 'Chemistry': 'chemistry', 'Sequencing': 'sequencing'},
            'atac': {'batch': 'techbatch', 'Sample': 'sample'}}


def obs(path):
    a = ad.read_h5ad(path, backed='r')
    o = a.obs.copy()
    a.file.close()
    return o


def main():
    out = os.path.join(INPUTS_DIR, 'batch_labels')
    os.makedirs(out, exist_ok=True)
    for T in DATASETS + ['MDD']:
        for m in ['rna', 'atac']:
            o = obs(raw_path(T, m))
            df = pd.DataFrame({'donor': o['donor'].astype(str).values}, index=o.index.astype(str))
            if T == 'MDD':
                src = obs(os.path.join(DATAPATH, 'mdd_data', f'{m}_17563_by_100000.h5ad'))
                src.index = src.index.astype(str)
                assert df.index.isin(src.index).all()
                key = 'OriginalSub' if m == 'rna' else 'BrainID'
                assert (src.loc[df.index, key].astype(str).values == df['donor'].values).all()
                for c, n in MDD_COLS[m].items():
                    df[n] = src.loc[df.index, c].astype(str).values
            df.index.name = 'barcode'
            df.to_csv(os.path.join(out, f'{T}_{m}.csv'))
            print(T, m, df.shape, {c: df[c].nunique() for c in df.columns}, flush=True)


if __name__ == '__main__':
    main()
