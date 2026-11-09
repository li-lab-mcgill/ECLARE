"""
Zero-shot runner for MOJITOO (Cheng et al., Bioinformatics 2022), mojitoo_env. MOJITOO is a *vertical* (paired) integration method:
it is shown in Fig. 2a after a dashed separator and labelled as vertical (reviewer comment R1.2; decision 2026-11-08).
As in the MOJITOO package (core.mojitoo): CCA (sklearn) between RNA PCA (dims 1-50) and ATAC LSI (dims 2-50) of paired source nuclei,
keeping canonical components with significant correlation (Pearson test, Benjamini-Hochberg, alpha 0.05), all fitted on source training
nuclei. Target RNA and ATAC nuclei are embedded separately by their modality's canonical variates (source PCA/LSI and CCA weights).
Component selection uses source correlations only, so the target pairing is never used.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from io_utils import common_argparser, load_pair, save_latents, write_json, RunRecorder, SourceFittedPCA, SourceFittedLSI

import numpy as np
from scipy import stats
from sklearn.cross_decomposition import CCA
from statsmodels.stats.multitest import multipletests

parser = common_argparser('MOJITOO zero-shot runner (vertical method, Supplement)')
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)

with rec.phase('load'):
    data = load_pair(args.source, args.target, args.rep, args.inputs_dir)

with rec.phase('train'):
    rna, atac = data['source_train']['rna'], data['source_train']['atac']
    pca = SourceFittedPCA(n_components=50, n_top_genes=2000).fit(rna.X)
    lsi = SourceFittedLSI(n_components=50).fit(atac.X)
    a, b = pca.transform(rna.X), lsi.transform(atac.X)[:, 1:]
    cca = CCA(n_components=min(a.shape[1], b.shape[1]), max_iter=1000)
    cca.fit(a, b)
    a_c, b_c = cca.transform(a, b)
    pvals = [stats.pearsonr(a_c[:, i], b_c[:, i])[1] for i in range(a_c.shape[1])]
    keep = multipletests(pvals, alpha=0.05, method='fdr_bh')[0]

with rec.phase('embed'):
    for part in ['target_eval', 'source_heldout']:
        r, t = data[part]['rna'], data[part]['atac']
        a_q, b_q = cca.transform(pca.transform(r.X), lsi.transform(t.X)[:, 1:])
        save_latents(args.outdir, part, a_q[:, keep], b_q[:, keep], r.obs_names)

write_json(os.path.join(args.outdir, 'info.json'), {
    'method': 'MOJITOO (vertical; Supplement only)', 'rna': 'PCA 50 of 2000 HVG (source)', 'atac': 'LSI 50, dims 2-50 (source)',
    'n_canonical_components_kept': int(keep.sum()), 'n_source_train': int(rna.n_obs)})
rec.write(n_source_train=int(rna.n_obs))
print('done', flush=True)
