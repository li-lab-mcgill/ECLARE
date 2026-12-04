"""
Re-score an existing mdd_grn.py arm with another peak-gene correlation setting, reusing its pairing and SEACells (2026-12-02).
The SEACell pseudobulks, the filtered brainSCOPE triplets and the tested TF / TG lists of each unit do not depend on --peak_gene_corr, so
only the sc-compReg likelihoods (stage 1, last step) and the group stage are recomputed:
  python mdd_grn_rescore.py --src H4B0pub --name H4B0pubs --peak_gene_corr spearman [--groups ...] [--n_jobs 4] [--keep_intermediate]
  python mdd_grn_rescore.py --src H4B0pub --check female_Ast_Case       # argsort re-score must reproduce the stored likelihoods
  python mdd_grn_rescore.py --src C2 --name C2s --groups female_ExN --from_units   # source arm ran the pair stage only (2026-12-03)
The new arm holds symlinks to the source SEACell files and grn_filtered_index.pkl; after the group stage the per-unit scompreg.pkl and the
groups' *.links files are deleted unless --keep_intermediate (disk), keeping groups/<group>/results.pkl as in mdd_grn.py.
"""
import os
import sys
import json
import pickle
import argparse
import warnings
from types import SimpleNamespace
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2'); os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('MKL_THREADING_LAYER', 'GNU')
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from common import setup_env
from mdd_data import SEXES, CELLTYPES, CONDITIONS, unit_name


def rescore_unit(src, dst, name, peak_gene_corr):
    import anndata, torch
    from eclare.data_utils import get_scompreg_loglikelihood
    sdir, udir = os.path.join(src, 'units', name), os.path.join(dst, 'units', name)
    done = os.path.join(udir, 'scompreg.pkl')
    if os.path.exists(done) or os.path.exists(os.path.join(udir, '.rescored')):
        return name
    os.makedirs(udir, exist_ok=True)
    torch.set_num_threads(2)
    u = pickle.load(open(os.path.join(sdir, 'scompreg.pkl'), 'rb'))
    grn = pd.read_pickle(os.path.join(src, 'grn_filtered_index.pkl'))
    rna_sc = anndata.read_h5ad(os.path.join(sdir, 'seacells_rna.h5ad')); atac_sc = anndata.read_h5ad(os.path.join(sdir, 'seacells_atac.h5ad'))
    X_rna = torch.from_numpy(np.asarray(rna_sc.X.toarray() if hasattr(rna_sc.X, 'toarray') else rna_sc.X))
    X_atac = torch.from_numpy(np.asarray(atac_sc.X.toarray() if hasattr(atac_sc.X, 'toarray') else atac_sc.X))
    ll, tg_expr, tfrps, tfrp_pred, slopes, intercepts, std_errs, intercept_stderrs = \
        get_scompreg_loglikelihood(grn, X_rna, X_atac, u['tgs'], u['tfs'], peak_gene_corr=peak_gene_corr)
    for f in ['seacells_rna.h5ad', 'seacells_atac.h5ad', 'pairs.csv.gz', 'diagnostics.json']:
        if os.path.exists(os.path.join(sdir, f)) and not os.path.lexists(os.path.join(udir, f)):
            os.symlink(os.path.join(sdir, f), os.path.join(udir, f))
    with open(done + '.tmp', 'wb') as f:
        pickle.dump(dict(loglik=ll, tg_expressions=tg_expr, tfrps=tfrps, tfrp_predictions=tfrp_pred, slopes=slopes, intercepts=intercepts,
                         std_errs=std_errs, intercept_stderrs=intercept_stderrs, tgs=u['tgs'], tfs=u['tfs']), f)
    os.replace(done + '.tmp', done)
    return name


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True); p.add_argument('--name')
    p.add_argument('--peak_gene_corr', choices=['argsort', 'spearman'], default='spearman')
    p.add_argument('--groups', nargs='+', default=None); p.add_argument('--n_jobs', type=int, default=4)
    p.add_argument('--keep_intermediate', action='store_true')
    p.add_argument('--from_units', action='store_true',
                   help='also re-score groups whose source arm ran the pair stage only (units/<unit>/scompreg.pkl, no groups/<group>/results.pkl)')
    p.add_argument('--check', default=None, help='unit name: re-score with argsort into a temporary folder and compare with the stored likelihoods')
    a = p.parse_args()
    _, outpath, _ = setup_env()
    root = os.path.join(outpath, 'downstream', 'mdd_grn'); src = os.path.join(root, a.src)
    if a.check:
        import tempfile, shutil
        tmp = tempfile.mkdtemp(dir=os.environ.get('TMPDIR'))
        rescore_unit(src, tmp, a.check, 'argsort')
        new = pickle.load(open(os.path.join(tmp, 'units', a.check, 'scompreg.pkl'), 'rb'))
        old = pickle.load(open(os.path.join(src, 'units', a.check, 'scompreg.pkl'), 'rb'))
        o, n = old['loglik'], new['loglik']
        keys = sorted(set(o) & set(n)) if isinstance(o, dict) else None
        if keys is not None:
            diffs = [float(np.nanmax(np.abs(np.asarray(o[k], dtype=float) - np.asarray(n[k], dtype=float)))) for k in keys]
            print('genes', len(o), len(n), 'shared', len(keys), 'max abs diff', max(diffs), 'example', keys[0], np.ravel(np.asarray(o[keys[0]], dtype=float))[:3], np.ravel(np.asarray(n[keys[0]], dtype=float))[:3])
        else:
            print('max abs diff', float(np.nanmax(np.abs(np.asarray(o, dtype=float) - np.asarray(n, dtype=float)))))
        shutil.rmtree(tmp)
        return
    dst = os.path.join(root, a.name); os.makedirs(dst, exist_ok=True)
    if not os.path.lexists(os.path.join(dst, 'grn_filtered_index.pkl')):
        os.symlink(os.path.join(src, 'grn_filtered_index.pkl'), os.path.join(dst, 'grn_filtered_index.pkl'))
    json.dump(dict(src=a.src, peak_gene_corr=a.peak_gene_corr, groups=a.groups, rescored=True), open(os.path.join(dst, 'config.json'), 'w'), indent=1)
    has_units = lambda s, c: all(os.path.exists(os.path.join(src, 'units', unit_name(s, c, k), 'scompreg.pkl')) for k in CONDITIONS)
    groups = [(s, c) for s in SEXES for c in CELLTYPES if (a.groups is None or f'{s}_{c}' in a.groups)
              and (os.path.exists(os.path.join(src, 'groups', f'{s}_{c}', 'results.pkl')) or (a.from_units and has_units(s, c)))]
    from joblib import Parallel, delayed
    units = [unit_name(s, c, k) for s, c in groups for k in CONDITIONS]
    Parallel(n_jobs=a.n_jobs, backend='loky')(delayed(rescore_unit)(src, dst, u, a.peak_gene_corr) for u in units)
    import mdd_grn
    from eclare.post_hoc_utils import get_brain_gmt
    brain_gmt, _ = get_brain_gmt()
    ns = SimpleNamespace(peak_gene_corr=a.peak_gene_corr)
    Parallel(n_jobs=a.n_jobs, backend='loky')(delayed(mdd_grn.group_analysis)(s, c, ns, dst, brain_gmt) for s, c in groups)
    if not a.keep_intermediate:  # disk: keep results.pkl only
        for s, c in groups:
            if os.path.exists(os.path.join(dst, 'groups', f'{s}_{c}', 'results.pkl')):
                for k in CONDITIONS:
                    f = os.path.join(dst, 'units', unit_name(s, c, k), 'scompreg.pkl')
                    if os.path.exists(f):
                        os.remove(f); open(os.path.join(dst, 'units', unit_name(s, c, k), '.rescored'), 'w').close()
                gdir = os.path.join(dst, 'groups', f'{s}_{c}')
                for f in os.listdir(gdir):
                    if f.endswith('.links'):
                        os.remove(os.path.join(gdir, f))
    print(f'{a.name}: {len(groups)} groups re-scored with {a.peak_gene_corr}', flush=True)


if __name__ == '__main__':
    main()
