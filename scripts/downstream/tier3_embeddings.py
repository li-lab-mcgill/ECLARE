"""
Tier 3 (full LMM, tiered_inference.tier3) of Fig. 5e / 5g on every saved Fig. 5 candidate embedding (user question 2026-11-17: is the
conservative model significant under any existing embedding? no retraining). Per embedding: the published graph recipe
(dev_mdd.build_graph: PCA, 200-NN, Leiden 0.6), new clusters mapped to the published branches (fig5_new_regime.branch_map), MDD nuclei
of the root + branch clusters, then tier3 with the new clusters as fixed effects (ordinal pseudotime and EGR1 scores are embedding-free).
  python tier3_embeddings.py [--arms NAME ...]  -> $OUTPATH/downstream/dev_mdd/tier3_embeddings/{tier3_<arm>.csv, tier3_all.csv}
"""
import os
import sys
import glob
import warnings
os.environ['OPENBLAS_NUM_THREADS'] = '2'; os.environ['OMP_NUM_THREADS'] = '2'; os.environ['MKL_NUM_THREADS'] = '2'
os.environ['MKL_THREADING_LAYER'] = 'GNU'; os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')
import argparse
import numpy as np
import pandas as pd
import anndata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env
from dev_mdd import load_reference, build_graph
from dev_mdd_stats import target_obs, egr1_obs
from fig5_new_regime import branch_map
from tiered_inference import tier3


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arms', nargs='*', default=None, help='arm names (default: every arm with a branch map in collapse_stats*/new_regime)')
    a = p.parse_args()
    _, outpath, _ = setup_env()
    dm = os.path.join(outpath, 'downstream', 'dev_mdd')
    out = os.path.join(dm, 'tier3_embeddings'); os.makedirs(out, exist_ok=True)
    arms = a.arms or sorted({os.path.basename(f)[len('branch_map_'):-4] for d in glob.glob(os.path.join(dm, 'collapse_stats*'))
                            for f in glob.glob(os.path.join(d, 'branch_map_*.csv'))})
    ref = load_reference()
    o_pt = target_obs(); o_pt['modality'] = o_pt['modality'].astype(str)
    o_eg = egr1_obs()
    res = []
    for arm in arms:
        f = os.path.join(out, f'tier3_{arm}.csv')
        if os.path.exists(f):
            res.append(pd.read_csv(f)); continue
        npy = os.path.join(dm, 'collapse', 'arms', f'{arm}.npy')
        if not os.path.exists(npy):
            print(arm, 'no latents', flush=True); continue
        X = np.load(npy).astype(np.float32); assert X.shape[0] == ref.n_obs
        ad = anndata.AnnData(X=X, obs=ref.obs[['modality', 'ordinal_pseudotime', 'source_or_target']].copy())
        build_graph(ad)
        tgt = (ad.obs.source_or_target == 'target').values
        new = ad.obs.loc[tgt, 'leiden'].astype(str)
        _, paths = branch_map(new, ref.obs.loc[new.index, 'leiden'], ad.obs.loc[tgt, 'ordinal_pseudotime'])
        keep = set(sum(paths.values(), []))
        if not paths['L23'] or not paths['L46']:
            print(arm, 'branch not recovered', paths, flush=True)
        rows = []
        o = o_pt.copy(); o['leiden'] = new.reindex(o.index).astype(str).values; o = o[o.leiden.isin(keep)]
        rows.append(tier3(o, 'pt', 'fig5e_pseudotime'))
        e = o_eg.copy(); e['leiden'] = new.reindex(e.index).astype(str).values; e = e[e.leiden.isin(keep)]
        rows.append(tier3(e, 'score_z', 'fig5g_egr1', rna_only=True))
        r = pd.concat(rows).assign(arm=arm, n_clusters=len(keep)); r.to_csv(f, index=False); res.append(r)
    allr = pd.concat(res); allr.to_csv(os.path.join(out, 'tier3_all.csv'), index=False)
    pd.set_option('display.width', 220)
    print(allr[(allr.sex == 'female') & allr.model.str.contains(r'\+ age')].pivot_table(index='arm', columns=['outcome', 'model'], values='p').round(3).to_string())


if __name__ == '__main__':
    main()
