"""
Three-tier Fig. 5e / 5g inference (tiered_inference.py, as used for the published clusters) on the branch clusters of a fig5_final.py
variant (2026-12-02), for the EDIT_GUIDE numbers (K1, K2, K6):
  tier 1  cluster-level descriptives (sign counts of case - control nucleus / donor mean differences per cluster x modality)
  tier 2  donor-level exploratory estimates (donor means of cluster-centred values; permutation p, bootstrap CI, Hedges g), plus the
          5g sensitivity variants (per-modality z-scores, RNA rows only) and per-branch 5g estimates
  tier 3  joint LMM (donor and donor x modality random effects, age, PMI, pH), as tiered_inference.tier3
  component average (tiered_inference.component_average): 1/4 sum of component-wise donor-level differences, all donors / complete donors
  python fig5_final_tiers.py --dir $OUTPATH/downstream/dev_mdd/branch/fig5_final/Lw01e8s0_off/joint9_r0.113  -> <dir>/tiers/
"""
import os, sys, argparse, warnings
os.environ.setdefault('MKL_THREADING_LAYER', 'GNU'); os.environ.setdefault('MPLBACKEND', 'Agg'); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dev_mdd import load_reference
from dev_mdd_stats import target_obs, egr1_obs
from tiered_inference import donor_components, tier1, tier2, tier3, component_average, COMPONENTS


def variant_paths(d):
    p = pd.read_csv(os.path.join(d, 'paths.csv'), dtype={'leiden': str, 'step': str})
    p = p[p.step.notna() & (p.step != '')]
    p['k'] = p.step.str.split('_').str[0].astype(int)
    paths = {}
    for br in ['L23', 'L46']:
        z = p[p.step.str.endswith(br) | ~p.step.str.contains('_')]
        paths[br] = z.sort_values('k').leiden.tolist()
    return paths


def main():
    a = argparse.ArgumentParser(); a.add_argument('--dir', required=True); a = a.parse_args()
    out = os.path.join(a.dir, 'tiers'); os.makedirs(out, exist_ok=True)
    ref = load_reference(); tgt = (ref.obs.source_or_target == 'target').values
    cl = pd.read_csv(os.path.join(a.dir, 'clusters.csv.gz'), index_col=0, dtype={'cluster': str})
    cl_of = pd.Series(cl['cluster'].values[tgt], index=ref.obs_names[tgt])
    paths = variant_paths(a.dir); on = sorted(set(sum(paths.values(), [])))
    print('paths', paths, flush=True)
    o = target_obs(); o['modality'] = o['modality'].astype(str); o['leiden'] = cl_of.reindex(o.index).values; o = o[o.leiden.isin(on)]
    e = egr1_obs(); e['leiden'] = cl_of.reindex(e.index).values; e = e[e.leiden.isin(on)]
    res = {}
    for name, d, value, lmm_value, rna_only, pooled in [('fig5e_pseudotime', o, 'pt', 'pt', False, False),
                                                        ('fig5g_egr1', e, 'score', 'score_z', True, True)]:
        dm, o_res, cols = donor_components(d, paths, value)
        dm.to_csv(os.path.join(out, f'donors_{name}.csv'))
        c1, sign, diag = tier1(o_res, dm, cols, paths, value, pooled_label=pooled)
        c1.to_csv(os.path.join(out, f'tier1_clusters_{name}.csv'), index=False)
        t2 = tier2(dm, cols); t2.insert(0, 'outcome', name)
        t3 = tier3(d, lmm_value, name, rna_only=rna_only)
        ca = pd.concat([component_average(dm, cols).assign(outcome=name),
                        component_average(dm[dm.n_components == 4], cols).assign(outcome=name + ' (complete donors)')])
        res[name] = dict(sign=sign.assign(outcome=name), diag=diag.assign(outcome=name), t2=t2, t3=t3, ca=ca)
    ## 5g sensitivity: per-modality z-scores; RNA rows only; per branch (RNA rows and pooled)
    extra = []
    dz, _, cz = donor_components(e, paths, 'score_z'); t = tier2(dz, cz); t.insert(0, 'outcome', 'fig5g_egr1_zscored'); extra.append(t)
    er = e[e.modality == 'RNA']
    dr, _, cr = donor_components(er, paths, 'score'); t = tier2(dr, cr); t.insert(0, 'outcome', 'fig5g_egr1_rna_only'); extra.append(t)
    for br in ['L23', 'L46']:
        for lab, dd in [('rna_only', er), ('pooled', e)]:
            db, _, cb = donor_components(dd, {br: paths[br], ('L46' if br == 'L23' else 'L23'): []}, 'score')
            cb = [c for c in cb if c.startswith(br) and db[c].notna().any()]
            t = tier2(db, cb); t.insert(0, 'outcome', f'fig5g_egr1_{lab}_{br}'); extra.append(t)
    sign = pd.concat([r['sign'] for r in res.values()]); diag = pd.concat([r['diag'] for r in res.values()])
    t2 = pd.concat([r['t2'] for r in res.values()] + extra); t3 = pd.concat([r['t3'] for r in res.values()])
    ca = pd.concat([r['ca'] for r in res.values()])
    for nm, df in [('tier1_signs', sign), ('tier1_donors', diag), ('tier2', t2), ('tier3', t3), ('tier2_component_average', ca)]:
        df.to_csv(os.path.join(out, f'{nm}.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    f = lambda x: f'{x:.3g}'
    print(sign.to_string())
    print(t2[[c for c in ['outcome', 'sex', 'analysis', 'n_case', 'n_control', 'effect', 'ci_low', 'ci_high', 'p', 'p_perm', 'hedges_g',
                          'p_holm_sexes'] if c in t2]].to_string(float_format=f))
    print(t3.to_string(float_format=f))
    print(ca.drop(columns=[c for c in ca if c.startswith('delta_')]).to_string(float_format=f))
    print('outputs in', out)


if __name__ == '__main__':
    main()
