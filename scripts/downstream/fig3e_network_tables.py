"""
Fig. 3e network edge tables (canvas note grn-samerule, 2026-12-02: the less stringent network as a CSV table rather than a Fig. 3e-like
drawing). One row per TF -> target edge: TF family, female ExN DESeq2 log2 fold change / adjusted p of TF and target, and whether the
edge is in the main-panel network (99.9th percentile, 5 of 5 seeds).
  python fig3e_network_tables.py -> fig3e_substitute/bundled/network_H4B_{q99.9_k5,q97.5_k4}_table.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import fig3e_networks as F

B = os.path.join(F.SUB, 'bundled')
FAM = {'EGR': 'EGR', 'AP-1': 'AP-1 (FOS / JUN)', 'other': 'ASCL1 (bHLH)'}
de = pd.read_pickle(os.path.join(F.SUB, 'deseq2_female_ExN_relabelled.pkl'))
main = pd.read_csv(os.path.join(B, 'network_H4B_q99.9_k5.csv'))
main_set = set(zip(main.TF, main.TG))
for tag in ['q99.9_k5', 'q97.5_k4']:
    n = pd.read_csv(os.path.join(B, f'network_H4B_{tag}.csv'))
    t = pd.DataFrame({'TF': n.TF, 'TF_family': [FAM[F.fam(x)] for x in n.TF], 'target': n.TG,
                      'TF_log2FC': de.log2FoldChange.reindex(n.TF).values, 'TF_padj': de.padj.reindex(n.TF).values,
                      'target_log2FC': de.log2FoldChange.reindex(n.TG).values, 'target_padj': de.padj.reindex(n.TG).values,
                      'in_main_network': [(a, b) in main_set for a, b in zip(n.TF, n.TG)]})
    t = t.sort_values(['TF_family', 'TF', 'target']).round({'TF_log2FC': 3, 'target_log2FC': 3})
    t.to_csv(os.path.join(B, f'network_H4B_{tag}_table.csv'), index=False, float_format='%.4g')
    print(tag, len(t), 'edges,', t.target.nunique(), 'targets; in main network:', int(t.in_main_network.sum()))
