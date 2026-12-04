"""
Compare the GRN analysis (mdd_grn.py) across arms and with the published outputs.

For each arm: MDD-DN enrichment per group (published background, Bonferroni over the 14 groups as in Fig. 3b; and with the
tested target genes as background), the NR4A2 -> ABHD17B edge and ABHD17B in-degree in female ExN, the Fig. 3e subnetwork;
and pairwise Jaccard overlaps of retained target genes and pruned TF-TG edges between arms (P1s0 vs P1s1 = run-to-run
variability of the published procedure).

  python compare_grn.py [arm ...]        (default: all arms with a summary)
Outputs: $OUTPATH/downstream/mdd_grn/comparison_*.csv
"""
import os
import sys
import json
import itertools
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env
from mdd_data import SEXES, CELLTYPES

PUBLISHED_DIR = 'enrichment_analyses_16103846_41'


def load_arm(root, arm):
    out = {}
    for s in SEXES:
        for c in CELLTYPES:
            p = os.path.join(root, arm, 'groups', f'{s}_{c}', 'results.pkl')
            if os.path.exists(p):
                r = pd.read_pickle(p)
                out[f'{s}_{c}'] = dict(tg=set(r['lr_filtered'].index), edges=set(map(tuple, r['grn_pruned'][['TF', 'TG']].drop_duplicates().values)))
    return out


def load_published(outpath):
    d = os.path.join(outpath, PUBLISHED_DIR)
    filt = pd.read_pickle(os.path.join(d, 'mean_grn_df_filtered_dict.pkl'))
    pruned = pd.read_pickle(os.path.join(d, 'mean_grn_df_filtered_pruned_dict.pkl'))
    return {f'{s}_{c}': dict(tg=set(filt[s][c]['TG']), edges=set(map(tuple, pruned[s][c][['TF', 'TG']].drop_duplicates().values)))
            for s in SEXES for c in CELLTYPES}


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def main():
    _, outpath, _ = setup_env()
    root = os.path.join(outpath, 'downstream', 'mdd_grn')
    arms = sys.argv[1:] or sorted(a for a in os.listdir(root) if os.path.exists(os.path.join(root, a, 'summary_groups.csv')))

    ## per-arm claims
    rows = []
    for arm in arms:
        cfg = json.load(open(os.path.join(root, arm, 'config.json')))
        g = pd.read_csv(os.path.join(root, arm, 'summary_groups.csv'), index_col=0)
        f3e = json.load(open(os.path.join(root, arm, 'summary_fig3e.json')))
        bonf = g.index[(g['mdd_dn_p'] * 14 < 0.05)].tolist()
        bonf_tested = g.index[(g['mdd_dn_p_tested_background'] * 14 < 0.05)].tolist()
        fe = g.loc['female_ExN'] if 'female_ExN' in g.index else None
        rows.append(dict(
            arm=arm, model=cfg['model'] if cfg['pairing'] == 'ot' else 'random pairing', dropout=cfg['dropout'] if cfg['pairing'] == 'ot' else '-',
            settings=f"{cfg['sex_match']}/{cfg['peak_gene_corr']}", n_groups=len(g),
            mdd_dn_bonferroni=len(bonf), mdd_dn_bonferroni_groups=';'.join(bonf),
            mdd_dn_bonferroni_tested_bg=len(bonf_tested), mdd_dn_bonferroni_tested_bg_groups=';'.join(bonf_tested),
            median_jaccard_tg_vs_published=g['jaccard_tg_vs_published'].median(), median_jaccard_edges_vs_published=g['jaccard_edges_vs_published'].median(),
            fExN_nr4a2_targets=fe['nr4a2_targets'] if fe is not None else None, fExN_nr4a2_abhd17b=fe['nr4a2_abhd17b'] if fe is not None else None,
            fExN_abhd17b_n_tfs=fe['abhd17b_n_tfs'] if fe is not None else None, fExN_abhd17b_rank=fe['abhd17b_indegree_rank'] if fe is not None else None,
            fExN_n_pruned_tgs=fe['n_pruned_tgs'] if fe is not None else None, fExN_top_hubs=fe['top_hubs'] if fe is not None else None,
            fig3e_constructed=f3e['constructed'], fig3e_n_nodes=f3e.get('n_nodes'), fig3e_jaccard_nodes=f3e.get('jaccard_nodes_vs_published'),
            groups_with_nr4a2_abhd17b=';'.join(g.index[g['nr4a2_abhd17b'].astype(bool)])))
    claims = pd.DataFrame(rows).set_index('arm')
    claims.to_csv(os.path.join(root, 'comparison_claims.csv'))

    ## pairwise overlaps (median over groups), including the published outputs
    sets = {'published': load_published(outpath)}
    sets.update({a: load_arm(root, a) for a in arms})
    names = list(sets)
    tg = pd.DataFrame(np.nan, index=names, columns=names); ed = tg.copy()
    for a, b in itertools.product(names, names):
        common = sorted(set(sets[a]) & set(sets[b]))
        if common:
            tg.loc[a, b] = np.median([jaccard(sets[a][k]['tg'], sets[b][k]['tg']) for k in common])
            ed.loc[a, b] = np.median([jaccard(sets[a][k]['edges'], sets[b][k]['edges']) for k in common])
    tg.to_csv(os.path.join(root, 'comparison_jaccard_tg.csv')); ed.to_csv(os.path.join(root, 'comparison_jaccard_edges.csv'))

    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 80)
    print(claims.drop(columns=['mdd_dn_bonferroni_groups', 'mdd_dn_bonferroni_tested_bg_groups', 'fExN_top_hubs']).T.to_string())
    print('\nmedian Jaccard of retained target genes (over groups):\n', tg.round(2).to_string())
    print('\nmedian Jaccard of pruned TF-TG edges (over groups):\n', ed.round(2).to_string())


if __name__ == '__main__':
    main()
