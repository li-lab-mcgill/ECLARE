"""
Dead hidden layers of the Fig. 5 KD-CLIP students (2026-11-13). A nucleus whose activations are all zero after some hidden ReLU (eval mode)
gets a latent that does not depend on its data: in eval mode it lands on a single shared point; with dropout on (the published inference)
dropout is applied after each ReLU, so its latent is a constant vector perturbed by dropout masks only.
  per job x dataset x modality: fraction of nuclei with an all-zero layer, per ReLU layer and any layer (eval mode)
  published model: where its dead nuclei sit in the stored published embedding (Fig. 5b) and in arms of fig5_candidates.py
    (share of their 30 nearest neighbours that are also dead vs their prevalence; Leiden clusters and imputed labels they take)
  python fig5_dead_units.py -> $OUTPATH/downstream/dev_mdd/collapse/{dead_units.csv, dead_published.csv}
"""
import os
import sys
import glob
import warnings

os.environ['OPENBLAS_NUM_THREADS'] = '2'; os.environ['OMP_NUM_THREADS'] = '2'; os.environ['MKL_NUM_THREADS'] = '2'
os.environ['MKL_THREADING_LAYER'] = 'GNU'
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env, load_student
from dev_mdd import load_reference, raw_features

torch.set_num_threads(2)
_, OUTPATH, _ = setup_env()
OUT = os.path.join(OUTPATH, 'downstream', 'dev_mdd', 'collapse')


def dead_masks(model, feats, n):
    """per ReLU layer: boolean (n,) all-zero activation in eval mode"""
    model.eval(); masks = None
    for (st, m), (mask, sub) in feats.items():
        X = torch.from_numpy(sub.X.toarray() if hasattr(sub.X, 'toarray') else np.asarray(sub.X)).float()
        h = X; layer_dead = []
        with torch.no_grad():
            for layer in (model.rna_to_core if m == 'RNA' else model.atac_to_core):
                h = layer(h)
                if isinstance(layer, torch.nn.ReLU):
                    layer_dead.append(((h > 0).sum(1) == 0).numpy())
        if masks is None:
            masks = [np.zeros(n, bool) for _ in layer_dead]
        for i, d in enumerate(layer_dead):
            masks[i][mask] = d
    return masks


def main():
    ref = load_reference(); feats = raw_features(ref); n = ref.n_obs
    part = (ref.obs.source_or_target.astype(str) + '_' + ref.obs.modality.astype(str)).values
    jobs = ['kd_clip_mdd_07185908', 'clip_mdd_04163347'] + sorted(
        os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(p)))))
        for pat in ['kd_clip_mdd_dm*', 'kd_clip_mdd_f5*', 'clip_mdd_f5T*']  # students; retrained teachers (run_teacher_fig5.sh)
        for p in glob.glob(os.path.join(OUTPATH, pat, 'MDD', 'PFC_Zhu', '0', 'model_uri.txt')) if 'smoke' not in p)
    rows, pub_dead = [], None
    for job in jobs:
        model, info = load_student(f'{job}:MDD/PFC_Zhu:0')
        masks = dead_masks(model, feats, n)
        anyd = np.any(masks, axis=0) if masks else np.zeros(n, bool)
        if job == 'kd_clip_mdd_07185908':
            pub_dead = anyd
        for pt in sorted(set(part)):
            sel = part == pt
            r = dict(job=job, part=pt, dead_any=float(anyd[sel].mean()))
            for i, mk in enumerate(masks):
                r[f'dead_layer{i + 1}'] = float(mk[sel].mean())
            rows.append(r)
        print(job, {r['part']: round(r['dead_any'], 3) for r in rows if r['job'] == job}, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'dead_units.csv'), index=False)

    ## the published model's dead nuclei in the stored published embedding and in candidate arms
    out = []
    arms = {'PUB stored (published Fig. 5)': np.asarray(ref.X)}
    for a in ['P_on', 'P_mc', 'P_off']:
        f = os.path.join(OUT, 'arms', f'{a}.npy')
        if os.path.exists(f):
            arms[a] = np.load(f)
    lab_pub = ref.obs.most_common_cluster.astype(object).values; lei_pub = ref.obs.leiden.astype(str).values
    tgt = (ref.obs.source_or_target == 'target').values
    for name, X in arms.items():
        nn = NearestNeighbors(n_neighbors=31).fit(X).kneighbors(X, return_distance=False)[:, 1:]
        r = dict(arm=name, prevalence=float(pub_dead.mean()), dead_nbrs_of_dead=float(pub_dead[nn[pub_dead]].mean()),
                 dead_nbrs_of_alive=float(pub_dead[nn[~pub_dead]].mean()))
        if name.startswith('PUB'):
            d = pd.Series(lei_pub[pub_dead]).value_counts(normalize=True)
            r['top_leiden_of_dead'] = ', '.join(f'{k}:{v:.2f}' for k, v in d.head(4).items())
            r['leiden_entropy_ratio'] = float(-(d * np.log(d)).sum() / np.log(len(set(lei_pub))))
            md = pub_dead & tgt
            r['mdd_dead_imputed'] = ', '.join(f'{k}:{v:.2f}' for k, v in pd.Series(lab_pub[md]).value_counts(normalize=True).items())
            r['mdd_alive_imputed'] = ', '.join(f'{k}:{v:.2f}' for k, v in pd.Series(lab_pub[~pub_dead & tgt]).value_counts(normalize=True).items())
            dev = ref.obs.ClustersMapped.astype(str).values
            sd = pub_dead & ~tgt
            r['dev_dead_labels'] = ', '.join(f'{k}:{v:.2f}' for k, v in pd.Series(dev[sd]).value_counts(normalize=True).items())
        out.append(r)
    o = pd.DataFrame(out); o.to_csv(os.path.join(OUT, 'dead_published.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 120)
    print(pd.DataFrame(rows).round(3).to_string(index=False)); print(o.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
