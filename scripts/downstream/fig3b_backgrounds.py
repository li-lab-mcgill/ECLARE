import os, sys, h5py, numpy as np, pandas as pd
sys.path.insert(0, '/home/mcb/users/dmannk/scMultiCLIP/ECLARE/scripts/downstream')
from common import setup_env
from mdd_enrichment import arm_groups, relabelled_deseq2, enrichr, MDD_DN, N_GROUPS
from eclare.post_hoc_utils import get_brain_gmt
_, outpath, datapath = setup_env()
gmt, _ = get_brain_gmt()
gmt_genes = set().union(*map(set, gmt.values()))
with h5py.File(os.path.join(datapath, 'mdd_data', 'rna_17563_by_100000.h5ad'), 'r') as f:
    measured = set(f['var/_index'][:].astype(str))
de = relabelled_deseq2(outpath)
rows = []
for group, kept, tested in arm_groups(outpath, 'P0'):
    expressed = set(de[group].index[de[group]['padj'].notna()]) if group in de else None
    bgs = {'default (all Brain.GMT genes)': None, 'measured genes (17,563)': measured & gmt_genes | measured,
           'expressed in group (DESeq2-tested)': expressed, 'tested target genes': tested}
    r = dict(group=group, n_kept=len(kept))
    for name, bg in bgs.items():
        if name != 'default (all Brain.GMT genes)' and bg is None:
            continue
        res = enrichr(kept, gmt, background=bg)
        m = res[res['Term'] == MDD_DN]
        r[name] = float(m['Adjusted P-value'].iloc[0]) if len(m) else np.nan
    # MDD-DN rate in each universe
    rows.append(r)
df = pd.DataFrame(rows)
mdd = set(gmt[MDD_DN])
rate = {k: len(mdd & u) / len(u) for k, u in [('Brain.GMT genes', gmt_genes), ('measured', measured)]}
print('MDD-DN rate:', {k: round(100 * v, 2) for k, v in rate.items()})
pd.set_option('display.width', 220); print(df.round(4).to_string(index=False))
df.to_csv(os.path.join(outpath, 'downstream', 'mdd_enrichment', 'fig3b_backgrounds.csv'), index=False)
