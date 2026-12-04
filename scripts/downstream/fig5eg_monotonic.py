"""
Monotonicity of the Fig. 5e / 5g curves (2026-12-01) for arms of fig5eg_branch.py (fig5eg/<tag>/{graph.csv.gz, paths.csv, tier3.csv}).
Per arm x figure x sex x modality x branch x condition: per-cluster means along the branch (as plotted; clusters with >= 3 nuclei), then
  |rho|   absolute Spearman of step vs mean (1 = perfectly monotone in either direction)
  sign_consistency  share of consecutive steps that move in the majority direction
Summaries per arm: mean |rho| and sign consistency over the female curves (main panels: 5e RNA + ATAC, 5g RNA) and over all curves, plus
the tier-3 numbers (5e female / male joint LMM, 5g RNA-only LMM).
  python fig5eg_monotonic.py --tags STORED Lw01e8s0_off_k9 ... -> $OUTPATH/downstream/dev_mdd/branch/fig5eg/monotonic.csv (+ printed table)
"""
import os, sys, argparse, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dev_mdd_stats import target_obs, egr1_obs
from fig5eg_branch import FIG


def curves(tag, o0, e0, tgt):
    g = pd.read_csv(os.path.join(FIG, tag, 'graph.csv.gz'), index_col=0, dtype={'leiden': str})
    g = g[tgt]   # MDD nuclei (unique names; PFC_Zhu barcodes repeat across modalities)
    p = pd.read_csv(os.path.join(FIG, tag, 'paths.csv'), dtype={'leiden': str, 'step': str})
    p = p[p.step.notna() & (p.step != '')]
    paths = {}
    for br in ['L23', 'L46']:
        z = p[p.step.str.endswith(br) | ~p.step.str.contains('_')].copy()
        z['k'] = z.step.str.split('_').str[0].astype(int)
        z = z[z.step.str.endswith(br) | (z.k < z[z.step.str.endswith(br)].k.min())]   # shared steps before the branch-specific ones
        paths[br] = z.sort_values('k').leiden.tolist()
    rows = []
    for fig, d, val in [('5e', o0, 'pt'), ('5g', e0, 'score')]:
        d = d.copy()
        if g is not None:
            d['leiden'] = g['leiden'].reindex(d.index).values
        else:   # stored published graph: Leiden ids of the stored reference (egr1_obs carries renamed ids)
            d['leiden'] = o0['leiden'].reindex(d.index).values
        for sex in ['female', 'male']:
            for mod in ['RNA', 'ATAC']:
                for br, path in paths.items():
                    for cond, c in [('case', 1), ('control', 0)]:
                        x = d[(d.Sex == sex) & (d.modality == mod) & (d.case == c)]
                        m = [x[x.leiden == cl][val].mean() if (x.leiden == cl).sum() >= 3 else np.nan for cl in path]
                        m = np.array(m, float); ok = np.isfinite(m)
                        if ok.sum() < 3:
                            continue
                        y = m[ok]; dif = np.sign(np.diff(y)); maj = np.sign(dif.sum()) if dif.sum() != 0 else 1
                        rows.append(dict(tag=tag, fig=fig, sex=sex, modality=mod, branch=br, cond=cond, n_steps=int(ok.sum()),
                                         abs_rho=abs(spearmanr(np.arange(ok.sum()), y)[0]), sign_consistency=float((dif == maj).mean())))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--tags', nargs='+', required=True); a = p.parse_args()
    from dev_mdd import load_reference
    tgt = (load_reference().obs.source_or_target == 'target').values
    o0 = target_obs(); o0['modality'] = o0['modality'].astype(str); e0 = egr1_obs()
    c = pd.concat([curves(t, o0, e0, tgt) for t in a.tags])
    c.to_csv(os.path.join(FIG, 'monotonic.csv'), index=False)
    c = c.reset_index(drop=True)
    main_panels = ((c.fig == '5e') | ((c.fig == '5g') & (c.modality == 'RNA'))) & (c.sex == 'female')
    f = c[main_panels]
    s = pd.DataFrame({'mono_female': f.groupby('tag').abs_rho.mean(), 'signcons_female': f.groupby('tag').sign_consistency.mean(),
                      'mono_5e_f': f[f.fig == '5e'].groupby('tag').abs_rho.mean(), 'mono_5g_f': f[f.fig == '5g'].groupby('tag').abs_rho.mean()})
    s['mono_all'] = c.groupby('tag').abs_rho.mean()
    for t in a.tags:
        f = os.path.join(FIG, t, 'tier3.csv')
        if os.path.exists(f):
            t3 = pd.read_csv(f)
            g = lambda out, sex, model: t3[(t3.outcome == out) & (t3.sex == sex) & (t3.model == model)]
            r = g('fig5e_pseudotime', 'female', 'joint LMM + age + PMI + pH'); s.loc[t, '5e_f_eff'] = r.effect.iloc[0]; s.loc[t, '5e_f_p'] = r.p.iloc[0]
            r = g('fig5e_pseudotime', 'male', 'joint LMM + age + PMI + pH'); s.loc[t, '5e_m_p'] = r.p.iloc[0]
            r = g('fig5g_egr1', 'female', 'RNA-only LMM + age + PMI + pH'); s.loc[t, '5g_f_eff'] = r.effect.iloc[0]; s.loc[t, '5g_f_p'] = r.p.iloc[0]
            r = g('fig5g_egr1', 'male', 'RNA-only LMM + age + PMI + pH'); s.loc[t, '5g_m_p'] = r.p.iloc[0]
            ct = pd.read_csv(os.path.join(FIG, t, 'cluster_tests.csv'))
            s.loc[t, 'marks_f'] = int(((ct.sex == 'female') & (ct.p < 0.05)).sum())
    pd.set_option('display.width', 250)
    print(s.sort_values('mono_female', ascending=False).round(3).to_string())
    s.to_csv(os.path.join(FIG, 'monotonic_summary.csv'))


if __name__ == '__main__':
    main()
