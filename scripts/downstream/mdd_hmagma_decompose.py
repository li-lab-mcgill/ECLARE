"""
Why the H-MAGMA result moved between the submitted SI and the rebase (2026-12-03): same H-MAGMA gene-level statistics and MAGMA command,
three target-gene definitions per sex x cell type:
  P0       sc-compReg targets of the published run (submitted SI; checks the pipeline against magma_results_dict.pkl)
  consh4   targets retained in >= 8 of the 15 runs, original settings (substring sex match, argsort peak-gene correlation)
  consh4c  same, corrected settings (adopted; = mdd_hmagma/consh4c/magma.gsa.out)
  python mdd_hmagma_decompose.py [--par 3] -> $OUTPATH/downstream/mdd_hmagma/decompose/{<arm>.gsa.out, decompose.csv}
"""
import os
import sys
import argparse
import subprocess
from glob import glob
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pandas as pd
from common import setup_env


def read_gsa(path):
    with open(path) as f:
        skip = next(i for i, l in enumerate(f) if l.startswith('VARIABLE'))
    return pd.read_csv(path, sep=r'\s+', skiprows=skip)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--par', type=int, default=3); a = ap.parse_args()
    eclare_root, outpath, datapath = setup_env()
    from mdd_enrichment import arm_groups
    from mdd_great_hmagma import gencode_symbol_map
    sym = gencode_symbol_map(datapath)
    d = os.path.join(outpath, 'downstream', 'mdd_hmagma', 'decompose'); os.makedirs(d, exist_ok=True)
    mag = glob(os.path.join(eclare_root, 'magma_v1.10*'))[0] + '/magma'
    raw = os.path.join(datapath, 'MDD_H_MAGMA', 'mdd_h_magma.genes.raw')
    sets = {}
    for arm in ['P0', 'consh4', 'consh4c']:
        sets[arm] = {g: set(kept) for g, kept, _ in arm_groups(outpath, arm)}
        with open(os.path.join(d, f'{arm}_sets.txt'), 'w') as f:
            for g, kept in sets[arm].items():
                f.write(f'{g} ' + ' '.join(sorted({e for s in kept for e in sym.get(s, ())})) + '\n')
    cmds = [f'{mag} --gene-results {raw} --set-annot {d}/{arm}_sets.txt --model self-contained correct=all --out {d}/{arm}'
            for arm in sets if not os.path.exists(f'{d}/{arm}.gsa.out')]
    with ThreadPoolExecutor(a.par) as ex:
        list(ex.map(lambda c: subprocess.run(c, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), cmds))
    rows = []
    for arm in sets:
        t = read_gsa(f'{d}/{arm}.gsa.out').set_index('VARIABLE')
        for g in t.index:
            rows.append(dict(arm=arm, group=g, n_targets=len(sets[arm][g]), beta=t.loc[g, 'BETA'], p=t.loc[g, 'P']))
    df = pd.DataFrame(rows)
    ## overlap of the target sets with the submitted (P0) ones
    df['jaccard_vs_P0'] = [len(sets[r.arm][r.group] & sets['P0'].get(r.group, set())) / max(1, len(sets[r.arm][r.group] | sets['P0'].get(r.group, set())))
                           for r in df.itertuples()]
    df.to_csv(os.path.join(d, 'decompose.csv'), index=False)
    piv = df.pivot(index='group', columns='arm', values='p')[['P0', 'consh4', 'consh4c']]
    piv['n_P0'] = df[df.arm == 'P0'].set_index('group').n_targets; piv['n_c'] = df[df.arm == 'consh4c'].set_index('group').n_targets
    piv['jacc_c_vs_P0'] = df[df.arm == 'consh4c'].set_index('group').jaccard_vs_P0
    print(piv.round(3).to_string())


if __name__ == '__main__':
    main()
