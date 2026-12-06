#!/usr/bin/env python
"""Build the tutorial dataset (raw counts) from the benchmark inputs of the manuscript.

    python reproducibility/make_tutorial_data.py --inputs $ZS_INPUTS --out eclare_tutorial_data [--n 6000 --seed 0]

Three paired multiome datasets of human prefrontal cortex: DLPFC_Anderson (GEO GSE214637), DLPFC_Ma (GSE207334) and PFC_Zhu
(GSE204684). For each, a random subset of nuclei (both modalities of the same nuclei, raw counts, obs: cell_type, donor); every gene
of the benchmark inputs, and the peaks (the dataset's own peak set) with at least one count in the subset. Writes
<dataset>_{rna,atac}.h5ad, gene_coords_grch38.tsv (gene coordinates from GENCODE v38, written by
scripts/benchmark_zeroshot/gene_coords.py), README.md and SHA256SUMS.
"""
import argparse, hashlib, os, shutil
import numpy as np
import anndata as ad
import scipy.sparse as sp

DATASETS = {'DLPFC_Anderson': 'GSE214637', 'DLPFC_Ma': 'GSE207334', 'PFC_Zhu': 'GSE204684'}

ap = argparse.ArgumentParser()
ap.add_argument('--inputs', default=os.environ.get('ZS_INPUTS', os.path.join(os.environ.get('OUTPATH', '.'), 'zeroshot_inputs')))
ap.add_argument('--out', required=True)
ap.add_argument('--n', type=int, default=6000)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rows = []
for d, acc in DATASETS.items():
    rna = ad.read_h5ad(os.path.join(a.inputs, 'raw', f'{d}_rna.h5ad'))
    atac = ad.read_h5ad(os.path.join(a.inputs, 'raw', f'{d}_atac.h5ad'))
    assert (rna.obs_names == atac.obs_names).all()
    keep = np.sort(np.random.default_rng(a.seed).choice(rna.n_obs, min(a.n, rna.n_obs), replace=False))
    rna, atac = rna[keep].copy(), atac[keep].copy()
    atac = atac[:, np.asarray((atac.X > 0).sum(axis=0)).ravel() > 0].copy()
    for x, m in ((rna, 'rna'), (atac, 'atac')):
        x.X = sp.csr_matrix(x.X, dtype=np.float32)
        x.obs = x.obs[['cell_type', 'donor']].astype(str).astype('category')
        x.uns['source'] = {'dataset': d, 'accession': acc, 'n_nuclei_sampled': int(len(keep)), 'seed': a.seed}
        x.write_h5ad(os.path.join(a.out, f'{d}_{m}.h5ad'), compression='gzip')
    rows.append(f'| {d} | {acc} | {rna.n_obs} | {rna.n_vars} | {atac.n_vars} | {rna.obs.cell_type.nunique()} | {rna.obs.donor.nunique()} |')
    print(d, rna.shape, atac.shape, flush=True)
shutil.copy(os.path.join(a.inputs, 'gene_coords_grch38.tsv'), a.out)
open(os.path.join(a.out, 'README.md'), 'w').write(f"""# ECLARE tutorial data

Raw-count subsets of three public paired multiome (snRNA-seq + snATAC-seq) datasets of human prefrontal cortex, used by the ECLARE
tutorials (https://github.com/li-lab-mcgill/ECLARE, `tutorials/`). Built by `reproducibility/make_tutorial_data.py` (seed {a.seed},
{a.n} nuclei per dataset) from the benchmark inputs of the ECLARE manuscript. RNA and ATAC files of a dataset hold the same nuclei
in the same order. `.obs`: `cell_type` (labels of the original study), `donor`. Peaks are each dataset's own peak set
(`chr:start-end`, GRCh38); genes are symbols. `gene_coords_grch38.tsv`: gene coordinates (GENCODE v38; 0-based start, end, strand)
used to link peaks to genes in Tutorial 3.

| Dataset | Accession | Nuclei | Genes | Peaks | Cell types | Donors |
|---|---|---|---|---|---|---|
{chr(10).join(rows)}

Please cite the original studies (see the ECLARE manuscript, Table S11) when using these data.
""")
with open(os.path.join(a.out, 'SHA256SUMS'), 'w') as f:
    for fn in sorted(os.listdir(a.out)):
        if fn.endswith(('.h5ad', '.tsv')):
            h = hashlib.sha256(open(os.path.join(a.out, fn), 'rb').read()).hexdigest()
            f.write(f'{h}  {fn}\n')
print('done')
