"""
Ordinal (CORAL) developmental score of every MDD ExN nucleus with the published Fig. 5 ordinal model (ordinal_14112531, trained on
PFC_Zhu), on the MDD files aligned to the PFC_Zhu features (the student's inputs). The score is the model's pre-bias CORAL output
(developmental_post_hoc.py); the published ordinal pseudotime is this score histogram-matched to donor age within each modality, so the
ranking within a modality is the same (checked on the reference nuclei). Writes per-nucleus scores, within-modality percentiles, and
replication tables for --mdd_upsample_csv (lowest-percentile nuclei upsampled).
  python mdd_ordinal_scores.py -> $OUTPATH/downstream/dev_mdd/branch/upsample/{mdd_ordinal_scores.csv.gz, reps_q<Q>x<K>.csv}
"""
import os, sys, warnings
os.environ.setdefault('MKL_THREADING_LAYER', 'GNU'); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, anndata, torch
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import setup_env
from dev_mdd import load_reference
torch.set_num_threads(8)


def main():
    import mlflow
    _, outpath, datapath = setup_env()
    out = os.path.join(outpath, 'downstream', 'dev_mdd', 'branch', 'upsample'); os.makedirs(out, exist_ok=True)
    uri = open(os.path.join(outpath, 'ordinal_14112531', 'model_uri.txt')).read().split()[1]
    model = mlflow.pytorch.load_model(uri, map_location='cpu').eval()
    rows = []
    for m, k in [('rna', 0), ('atac', 1)]:
        ad = anndata.read_h5ad(os.path.join(datapath, 'mdd_data', f'{m}_6816_by_55284_aligned_source_PFC_Zhu.h5ad'), backed='r')
        idx = np.where(ad.obs['ClustersMapped'].astype(str).values == 'ExN')[0]
        sc = []
        for i in range(0, len(idx), 5000):
            x = ad[idx[i:i + 5000]].to_memory().X
            x = torch.tensor(x.toarray() if hasattr(x, 'toarray') else x, dtype=torch.float32)
            with torch.no_grad():
                _, _, lat = model(x, modality=k)
                layer = model.ordinal_layer_rna if k == 0 else model.ordinal_layer_atac
                sc.append(layer.coral_weights(lat).flatten().numpy())
        sc = np.concatenate(sc)
        d = pd.DataFrame({'barcode': ad.obs_names[idx], 'modality': m.upper(), 'score': sc})
        d['pct'] = d['score'].rank(pct=True)
        rows.append(d)
        print(m, len(d), flush=True)
    d = pd.concat(rows)
    d.to_csv(os.path.join(out, 'mdd_ordinal_scores.csv.gz'), index=False)
    ref = load_reference(); o = ref.obs[ref.obs.source_or_target == 'target']
    for m in ['RNA', 'ATAC']:
        z = d[d.modality == m].set_index('barcode')['score']; oo = o[o.modality == m]
        print(m, 'Spearman with stored ordinal pseudotime (reference nuclei):',
              round(spearmanr(z.reindex(oo.index), oo.ordinal_pseudotime.astype(float), nan_policy='omit')[0], 4), 'n', int(z.reindex(oo.index).notna().sum()))
    for q, k in [(0.1, 4), (0.2, 3), (0.1, 8)]:
        r = d.assign(reps=np.where(d.pct <= q, k, 1))[['barcode', 'modality', 'reps']]
        r.to_csv(os.path.join(out, f'reps_q{int(q * 100)}x{k}.csv'), index=False)
    print('saved', out)


if __name__ == '__main__':
    main()
