"""
Shared input/output utilities of the zero-shot benchmark (Fig. 2a; zero-shot benchmark).

Task: every method is trained on a paired *source* dataset only, then embeds the RNA and ATAC nuclei of a held-out paired *target*
dataset separately (pairing of target nuclei is only used for evaluation). Rules shared by all methods:
  - identical features for source and target: genes intersected, source peaks mapped onto target peaks (prepare_inputs.py)
  - identical evaluation nuclei for all methods: 5000 target nuclei per replicate (splits/<dataset>.csv, column rep<r> == 'heldout')
  - per-cell normalization may use target data, but anything learned (feature selection, scaling statistics, IDF weights, PCA/LSI
    loadings, model weights) is fitted on source training nuclei only, then applied to target nuclei
  - each method writes latents_{target_eval,source_heldout}.npz (rna, atac, barcodes; rows paired), runtime.json and info.json
    in its leaf directory; metrics are computed centrally by evaluate_latents.py

This module only depends on numpy, scipy, pandas, scikit-learn and anndata, so that it can be imported from every method's environment.
"""
import os
import json
import time
import resource
from glob import glob

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

## ------------------------------------------------------------------ constants
DATASETS = ['DLPFC_Anderson', 'Midbrain_Adams', 'DLPFC_Ma', 'PFC_Zhu']  # order of hue_order in post_hoc_utils.combined_plot
LABEL_COL = {'DLPFC_Anderson': 'predicted.id', 'Midbrain_Adams': 'cell_type', 'DLPFC_Ma': 'subclass', 'PFC_Zhu': 'Cell type'}
UNPAIRED_TARGETS = ('MDD', 'Cortex_Velmeshev')  # targets with separate RNA and ATAC nuclei (no pairing; splits/<target>_{rna,atac}.csv)
TARGET_REFERENCES = {'Cortex_Velmeshev': ['PFC_Zhu', 'PFC_V1_Wang']}  # teacher sources of the unpaired targets that do not use all four brain datasets (Fig. 4)
DONOR_COL = {'DLPFC_Anderson': 'id', 'Midbrain_Adams': 'subject', 'DLPFC_Ma': 'samplename', 'PFC_Zhu': 'Donor ID'}
REPLICATE_SEEDS = {0: 0, 1: 1, 2: 2}
N_HELDOUT = 5000
SMOKE_LEAF = ('DLPFC_Ma', 'DLPFC_Anderson', 0)  # (source, target, replicate)

## folders from the environment (OUTPATH, DATAPATH, ZS_INPUTS); empty when unset, so that --help works without them
DATAPATH = os.environ.get('DATAPATH', '')
OUTPATH = os.environ.get('OUTPATH', '')
INPUTS_DIR = os.environ.get('ZS_INPUTS') or (os.path.join(OUTPATH, 'zeroshot_inputs') if OUTPATH else '')
GTF_GRCH38 = os.path.join(DATAPATH, 'genome_annot', 'gencode.v38.annotation.gtf')  # peaks are GRCh38 (checked against TSS coverage)


def all_pairs():
    return [(s, t) for t in DATASETS for s in DATASETS if s != t]


def raw_path(dataset, modality, inputs_dir=INPUTS_DIR):
    return os.path.join(inputs_dir, 'raw', f'{dataset}_{modality}.h5ad')


def features_prefix(source, target, inputs_dir=INPUTS_DIR):
    return os.path.join(inputs_dir, 'features', f'{source}__to__{target}')


def splits_path(dataset, inputs_dir=INPUTS_DIR):
    return os.path.join(inputs_dir, 'splits', f'{dataset}.csv')


## ------------------------------------------------------------------ inputs
def load_split(dataset, rep, inputs_dir=INPUTS_DIR):
    """Return (train_barcodes, heldout_barcodes, metadata) of a dataset for a replicate"""
    split = pd.read_csv(splits_path(dataset, inputs_dir), index_col=0, dtype={'barcode': str})
    split.index = split.index.astype(str)
    col = f'rep{rep}'
    return split.index[split[col] == 'train'], split.index[split[col] == 'heldout'], split[['cell_type', 'donor']]


def load_feature_map(source, target, inputs_dir=INPUTS_DIR):
    """Shared features of a (source, target) pair: gene names (identical in both), and target peak names with their source peaks"""
    prefix = features_prefix(source, target, inputs_dir)
    genes = pd.read_csv(prefix + '.genes.txt', header=None)[0].astype(str).values
    peaks = pd.read_csv(prefix + '.peaks.tsv', sep='\t')
    return genes, peaks['target_peak'].astype(str).values, peaks['source_peak'].astype(str).values


def _subset(adata, barcodes, features, rename=None):
    adata = adata[pd.Index(barcodes), :]
    adata = adata[:, pd.Index(features)].copy()
    if rename is not None:
        adata.var_names = pd.Index(rename)
    adata.X = sp.csr_matrix(adata.X, dtype=np.float32)
    return adata


def load_pair(source, target, rep, inputs_dir=INPUTS_DIR, parts=('source_train', 'source_heldout', 'target_eval'), modalities=('rna', 'atac')):
    """
    Raw counts (protein-coding genes, all peaks) restricted to the shared features of a (source, target) pair.
    Source peaks are renamed to their target peak names, so that var_names are identical across source and target.
    Returns {part: {modality: AnnData}}; obs has 'cell_type', 'donor' and 'part'; rows of RNA and ATAC are paired (same barcodes, same order).
    """
    genes, target_peaks, source_peaks = load_feature_map(source, target, inputs_dir)
    src_train, src_heldout, src_meta = load_split(source, rep, inputs_dir)
    wanted = {'source_train': (source, src_train, src_meta), 'source_heldout': (source, src_heldout, src_meta)}
    if 'target_eval' in parts:  # paired targets only (MDD evaluation nuclei: load_native_eval)
        _, tgt_eval, tgt_meta = load_split(target, rep, inputs_dir)
        wanted['target_eval'] = (target, tgt_eval, tgt_meta)

    out = {part: {} for part in parts}
    for modality in modalities:
        cache = {}
        for part in parts:
            dataset, barcodes, meta = wanted[part]
            if dataset not in cache:
                cache[dataset] = ad.read_h5ad(raw_path(dataset, modality, inputs_dir))
            full = cache[dataset]
            if modality == 'rna':
                adata = _subset(full, barcodes, genes)
            elif dataset == source:
                adata = _subset(full, barcodes, source_peaks, rename=target_peaks)
            else:
                adata = _subset(full, barcodes, target_peaks)
            adata.obs = meta.loc[adata.obs_names, ['cell_type', 'donor']].astype(str).copy()
            adata.obs['part'] = part
            out[part][modality] = adata
        del cache
    for part in parts:
        if len(modalities) == 2:
            assert (out[part]['rna'].obs_names == out[part]['atac'].obs_names).all()
    return out


## ------------------------------------------------------------------ native-protocol benchmarks (methods trained on the target itself)
def native_splits(target, rep, inputs_dir=INPUTS_DIR, mdd_pool='train'):
    """(train, eval, meta) per modality. Paired targets: the Fig. 2a split (same nuclei in both modalities; eval = the 5000 held-out
    nuclei). MDD: separate RNA and ATAC nuclei (prepare_native.py: eval from the published students' validation nuclei); training nuclei
    = the 40,000-nucleus pool of the benchmark (mdd_pool='train', default) or every non-evaluation nucleus (mdd_pool='all', downstream)."""
    col = f'rep{rep}'
    if target in UNPAIRED_TARGETS:
        out = {}
        for m in ['rna', 'atac']:
            s = pd.read_csv(os.path.join(inputs_dir, 'splits', f'{target}_{m}.csv'), index_col=0, dtype={'barcode': str}, low_memory=False)
            s.index = s.index.astype(str)
            tr = (s[col] == 'train') if mdd_pool == 'train' else (s[col] != 'eval')
            out[m] = (s.index[tr], s.index[s[col] == 'eval'], s[['cell_type', 'donor']])
        return ({m: out[m][0] for m in out}, {m: out[m][1] for m in out}, {m: out[m][2] for m in out})
    train, heldout, meta = load_split(target, rep, inputs_dir)
    return {'rna': train, 'atac': train}, {'rna': heldout, 'atac': heldout}, {'rna': meta, 'atac': meta}


def native_features(target, refs=None, inputs_dir=INPUTS_DIR):
    """Target-only methods: all target features. Reference-assisted methods: target genes and peaks shared with every reference
    dataset (intersection of the pairwise maps), plus, per reference, its peak mapped onto each target peak."""
    if not refs:
        names = {}
        for m in ['rna', 'atac']:
            a = ad.read_h5ad(raw_path(target, m, inputs_dir), backed='r'); names[m] = a.var_names.astype(str).copy(); a.file.close()
        return names['rna'], names['atac'], {}
    maps = {s: load_feature_map(s, target, inputs_dir) for s in refs}
    genes = maps[refs[0]][0]
    for s in refs[1:]:
        genes = genes[np.isin(genes, maps[s][0])]
    tpeaks = maps[refs[0]][1]
    for s in refs[1:]:
        tpeaks = tpeaks[np.isin(tpeaks, maps[s][1])]
    src_peaks = {s: pd.Series(maps[s][2], index=maps[s][1]).loc[tpeaks].values for s in refs}
    return pd.Index(genes), pd.Index(tpeaks), src_peaks


def load_native(target, rep, refs=None, n_train=None, n_ref=None, inputs_dir=INPUTS_DIR, mdd_pool='train'):
    """
    Data of a native-protocol run, with the pairing of target nuclei hidden:
      target_train: {rna, atac} target training nuclei, barcodes renamed 'rna_<bc>' / 'atac_<bc>' and rows shuffled independently
                    (paired targets: the same nuclei in both modalities, optional subsample of n_train nuclei)
      target_eval:  {rna, atac} evaluation nuclei with original barcodes (paired targets: rows paired; MDD: separate nuclei)
      refs:         {source: {rna, atac}} paired training nuclei of each reference dataset (optional subsample of n_ref nuclei),
                    peaks renamed to the target peaks they overlap
    obs: cell_type, donor, part.
    """
    rng = np.random.default_rng(1000 + REPLICATE_SEEDS[rep])
    train, evals, meta = native_splits(target, rep, inputs_dir, mdd_pool)
    genes, tpeaks, src_peaks = native_features(target, refs, inputs_dir)
    if n_train:
        if target in UNPAIRED_TARGETS:
            train = {m: pd.Index(rng.choice(train[m], min(n_train, len(train[m])), replace=False)) for m in train}
        else:
            keep = pd.Index(rng.choice(train['rna'], min(n_train, len(train['rna'])), replace=False))
            train = {'rna': keep, 'atac': keep}
    out = {'target_train': {}, 'target_eval': {}, 'refs': {}}
    for m in ['rna', 'atac']:
        full = ad.read_h5ad(raw_path(target, m, inputs_dir))
        feats = genes if m == 'rna' else tpeaks
        for part, bcs in [('target_train', train[m]), ('target_eval', evals[m])]:
            a = _subset(full, bcs, feats)
            a.obs = meta[m].loc[a.obs_names, ['cell_type', 'donor']].astype(str).copy()
            a.obs['part'] = part
            if part == 'target_train':
                a = a[rng.permutation(a.n_obs)].copy()
                a.obs_names = [f'{m}_{b}' for b in a.obs_names]
            out[part][m] = a
        del full
    for s in (refs or []):
        s_train, _, s_meta = load_split(s, rep, inputs_dir)
        if n_ref:
            s_train = pd.Index(rng.choice(s_train, min(n_ref, len(s_train)), replace=False))
        out['refs'][s] = {}
        for m in ['rna', 'atac']:
            full = ad.read_h5ad(raw_path(s, m, inputs_dir))
            a = _subset(full, s_train, genes) if m == 'rna' else _subset(full, s_train, src_peaks[s], rename=tpeaks)
            a.obs = s_meta.loc[a.obs_names, ['cell_type', 'donor']].astype(str).copy()
            a.obs['part'] = f'ref_{s}'
            out['refs'][s][m] = a
            del full
        assert (out['refs'][s]['rna'].obs_names == out['refs'][s]['atac'].obs_names).all()
    if target not in UNPAIRED_TARGETS:
        assert (out['target_eval']['rna'].obs_names == out['target_eval']['atac'].obs_names).all()
    return out


def load_native_eval(target, rep, genes, peaks, inputs_dir=INPUTS_DIR):
    """Evaluation nuclei of a native-protocol target, restricted to given (target-named) genes and peaks: {rna, atac}"""
    _, evals, meta = native_splits(target, rep, inputs_dir)
    out = {}
    for m, feats in [('rna', genes), ('atac', peaks)]:
        a = _subset(ad.read_h5ad(raw_path(target, m, inputs_dir)), evals[m], feats)
        a.obs = meta[m].loc[a.obs_names, ['cell_type', 'donor']].astype(str).copy()
        a.obs['part'] = 'target_eval'
        out[m] = a
    return out


def save_native(outdir, target, ev, rna_latents, atac_latents):
    """latents of the target evaluation nuclei ev = {rna, atac} (rows in the order of ev; MDD: separate RNA and ATAC nuclei)"""
    save_latents(outdir, 'target_eval', rna_latents, atac_latents, ev['rna'].obs_names,
                 atac_barcodes=ev['atac'].obs_names if target in UNPAIRED_TARGETS else None)


def batch_labels(target, modality, inputs_dir=INPUTS_DIR):
    """batch labels of a target's nuclei (batch effects; batch/batch_labels.py): index = raw-file barcode; columns donor (+ MDD techbatch,
    chemistry, sequencing / sample; + synbatch in the synthetic-batch inputs)"""
    df = pd.read_csv(os.path.join(inputs_dir, 'batch_labels', f'{target}_{modality}.csv'), index_col=0, dtype=str)
    df.index = df.index.astype(str)  # numeric barcodes (DLPFC_Ma) would otherwise be parsed as integers
    return df


def resolve_batch_key(target, key='auto', inputs_dir=INPUTS_DIR):
    """'auto': synbatch in synthetic-batch inputs, MDD sequencing batch (techbatch), else donor"""
    if key != 'auto':
        return key
    if 'synbatch' in batch_labels(target, 'rna', inputs_dir).columns:
        return 'synbatch'
    return 'techbatch' if target == 'MDD' else 'donor'


def attach_batch(data, target, key, inputs_dir=INPUTS_DIR):
    """obs['batch'] = batch label `key` for every target AnnData of a load_native() result (training barcodes are 'rna_<bc>' /
    'atac_<bc>'); the reference datasets' nuclei get their donor (reference-assisted methods)"""
    for part in ['target_train', 'target_eval']:
        for m, a in data[part].items():
            bc = [b.split('_', 1)[1] for b in a.obs_names] if part == 'target_train' else list(a.obs_names)
            a.obs['batch'] = batch_labels(target, m, inputs_dir).loc[bc, key].astype(str).values
    for s, d in data.get('refs', {}).items():
        for m, a in d.items():
            a.obs['batch'] = [f'{s}:{x}' for x in a.obs['donor'].astype(str)]
    return data


def native_argparser(description):
    from argparse import ArgumentParser
    parser = ArgumentParser(description=description)
    parser.add_argument('--target', required=True, choices=DATASETS + list(UNPAIRED_TARGETS), help='target dataset (paired benchmark target, MDD or Cortex_Velmeshev)')
    parser.add_argument('--rep', type=int, required=True, choices=list(REPLICATE_SEEDS), help='replicate: selects the split and the seed')
    parser.add_argument('--outdir', required=True, help='leaf directory <method_dir>/<target>/<none|ref|source>/<rep>')
    parser.add_argument('--source', default=None, help='single reference/teacher dataset (KD-CLIP, scButterfly)')
    parser.add_argument('--inputs_dir', default=INPUTS_DIR, help='benchmark inputs (raw counts, splits, feature maps); default $ZS_INPUTS or $OUTPATH/zeroshot_inputs')
    return parser


def reference_datasets(target, source=None):
    """References of reference-assisted methods: the brain datasets other than the target (all four for MDD), or one source"""
    if source:
        return [source]
    if target in TARGET_REFERENCES:
        return list(TARGET_REFERENCES[target])
    return [d for d in DATASETS if d != target]


## ------------------------------------------------------------------ source-fitted transforms
def normalize_log1p(X, target_sum=1e4):
    """Per-cell library-size normalization and log1p (uses only the cell itself)"""
    X = sp.csr_matrix(X, dtype=np.float32)
    lib = np.asarray(X.sum(axis=1)).ravel()
    lib[lib == 0] = 1
    X = sp.diags(target_sum / lib) @ X
    X.data = np.log1p(X.data)
    return X.tocsr()


def seurat_hvg(X_log, n_top=2000):
    """Highly variable genes (Seurat flavor: dispersion normalized within mean bins) of log-normalized data; returns a boolean mask"""
    X_exp = X_log.copy()
    X_exp.data = np.expm1(X_exp.data)
    mean = np.asarray(X_exp.mean(axis=0)).ravel()
    mean_sq = np.asarray(X_exp.multiply(X_exp).mean(axis=0)).ravel()
    var = (mean_sq - mean ** 2) * X_exp.shape[0] / max(X_exp.shape[0] - 1, 1)
    mean[mean == 0] = 1e-12
    dispersion = np.log(np.maximum(var / mean, 1e-12))
    log_mean = np.log1p(mean)
    bins = pd.cut(log_mean, bins=20)
    disp = pd.Series(dispersion)
    grouped = disp.groupby(bins, observed=False)
    norm = (disp - grouped.transform('mean')) / grouped.transform('std').replace(0, 1).fillna(1)
    norm = norm.fillna(-np.inf).values
    mask = np.zeros(X_log.shape[1], dtype=bool)
    mask[np.argsort(-norm)[:n_top]] = True
    return mask


class SourceFittedPCA:
    """log-normalize -> HVG (source) -> z-score with source statistics (clipped at max_value) -> PCA loadings of source"""

    def __init__(self, n_components=100, n_top_genes=2000, max_value=10, random_state=0):
        self.n_components, self.n_top_genes, self.max_value, self.random_state = n_components, n_top_genes, max_value, random_state

    def fit(self, X_counts):
        from sklearn.utils.extmath import randomized_svd
        X_log = normalize_log1p(X_counts)
        self.hvg_mask = seurat_hvg(X_log, self.n_top_genes)
        Z = self._scale(X_log[:, self.hvg_mask], fit=True)
        _, S, Vt = randomized_svd(Z, self.n_components, random_state=self.random_state)
        self.components_ = Vt
        return self

    def _scale(self, X_log, fit=False):
        X = np.asarray(X_log.todense()) if sp.issparse(X_log) else np.asarray(X_log)
        if fit:
            self.mean_ = X.mean(axis=0)
            self.std_ = X.std(axis=0, ddof=1)
            self.std_[self.std_ == 0] = 1
        Z = (X - self.mean_) / self.std_
        return np.clip(Z, None, self.max_value).astype(np.float32)

    def transform(self, X_counts):
        X_log = normalize_log1p(X_counts)
        return self._scale(X_log[:, self.hvg_mask]) @ self.components_.T


class SourceFittedLSI:
    """LSI as in scglue.data.lsi (Seurat v3 TF-IDF, l1 normalization, log1p(x * 1e4), truncated SVD, per-cell standardization),
    with IDF weights and singular vectors of the source, so that target nuclei are projected without refitting"""

    def __init__(self, n_components=100, n_iter=15, random_state=0):
        self.n_components, self.n_iter, self.random_state = n_components, n_iter, random_state

    def _tfidf_norm(self, X_counts):
        from sklearn.preprocessing import normalize
        X = sp.csr_matrix(X_counts, dtype=np.float32)
        rowsum = np.asarray(X.sum(axis=1)).ravel()
        rowsum[rowsum == 0] = 1
        tf = sp.diags(1 / rowsum) @ X
        X = (tf @ sp.diags(self.idf_)).tocsr()
        X = normalize(X, norm='l1')
        X.data = np.log1p(X.data * 1e4)
        return X

    def fit(self, X_counts):
        from sklearn.utils.extmath import randomized_svd
        colsum = np.asarray(sp.csr_matrix(X_counts).sum(axis=0)).ravel()
        colsum[colsum == 0] = np.inf  # peaks never accessible in the source get zero weight
        self.idf_ = (X_counts.shape[0] / colsum).astype(np.float32)
        _, self.S_, self.Vt_ = randomized_svd(self._tfidf_norm(X_counts), self.n_components, n_iter=self.n_iter, random_state=self.random_state)
        return self

    def transform(self, X_counts):
        U = np.asarray(self._tfidf_norm(X_counts) @ self.Vt_.T) / self.S_
        U -= U.mean(axis=1, keepdims=True)
        sd = U.std(axis=1, ddof=1, keepdims=True)
        sd[sd == 0] = 1  # nuclei without counts in the shared peaks: all-zero LSI instead of NaN
        U /= sd
        return U.astype(np.float32)


## ------------------------------------------------------------------ genomic annotation (GRCh38)
def gene_coords(inputs_dir=INPUTS_DIR):
    """gene_name -> chrom, chromStart (0-based), chromEnd, strand (gencode v38; gene_coords.py)"""
    return pd.read_csv(os.path.join(inputs_dir, 'gene_coords_grch38.tsv'), sep='\t').set_index('gene_name')


def parse_peaks(peak_names):
    split = pd.Series(np.asarray(peak_names)).str.split(r'[:-]', expand=True)
    return pd.DataFrame({'chrom': split[0].values, 'start': split[1].astype(int).values, 'end': split[2].astype(int).values})


def gene_peak_mask(genes, peaks, inputs_dir=INPUTS_DIR, upstream=2000):
    """Binary peaks x genes matrix: peak overlaps the gene body extended by `upstream` bp upstream of the TSS (strand-aware),
    the usual definition of gene activity (e.g. Signac GeneActivity, scJoint). Genes without GRCh38 coordinates get no peaks."""
    coords = gene_coords(inputs_dir).reindex(pd.Index(genes))
    coords['pos'] = np.arange(len(genes))
    pk = parse_peaks(peaks)
    rows, cols = [], []
    for chrom, g in coords.dropna(subset=['chrom']).groupby('chrom'):
        p_idx = np.where(pk['chrom'].values == chrom)[0]
        if len(p_idx) == 0:
            continue
        order = np.argsort(pk['start'].values[p_idx])
        p_idx = p_idx[order]
        p_start, p_end = pk['start'].values[p_idx], pk['end'].values[p_idx]
        max_len = int((p_end - p_start).max())
        g_pos = g['pos'].values
        g_start = np.where(g['strand'].values == '+', g['chromStart'].values - upstream, g['chromStart'].values).astype(int)
        g_end = np.where(g['strand'].values == '+', g['chromEnd'].values, g['chromEnd'].values + upstream).astype(int)
        lo = np.searchsorted(p_start, g_start - max_len, side='left')
        hi = np.searchsorted(p_start, g_end, side='right')
        for gi, a, b, s, e in zip(g_pos, lo, hi, g_start, g_end):
            cand = np.arange(a, b)
            hit = cand[(p_end[cand] > s) & (p_start[cand] < e)]
            rows.extend(p_idx[hit]); cols.extend([gi] * len(hit))
    return sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(peaks), len(genes)))


def gene_activity(atac_counts, mask):
    """cells x genes gene-activity counts: sum of counts in peaks linked to each gene"""
    return (sp.csr_matrix(atac_counts) @ mask).tocsr()


## ------------------------------------------------------------------ outputs
def leaf_dir(method_dir, source, target, rep):
    return os.path.join(method_dir, target, source, str(rep))


def save_latents(outdir, part, rna_latents, atac_latents, barcodes, atac_barcodes=None):
    """rows of rna and atac are paired (same barcodes), unless atac_barcodes is given (unpaired target, e.g. MDD)"""
    rna_latents, atac_latents = np.asarray(rna_latents, dtype=np.float32), np.asarray(atac_latents, dtype=np.float32)
    assert np.isfinite(rna_latents).all() and np.isfinite(atac_latents).all(), f'non-finite latents in {part}'
    if atac_barcodes is None:
        assert rna_latents.shape == atac_latents.shape and rna_latents.shape[0] == len(barcodes), (rna_latents.shape, atac_latents.shape, len(barcodes))
        np.savez_compressed(os.path.join(outdir, f'latents_{part}.npz'), rna=rna_latents, atac=atac_latents, barcodes=np.asarray(barcodes).astype(str))
    else:
        assert rna_latents.shape[0] == len(barcodes) and atac_latents.shape[0] == len(atac_barcodes) and rna_latents.shape[1] == atac_latents.shape[1]
        np.savez_compressed(os.path.join(outdir, f'latents_{part}.npz'), rna=rna_latents, atac=atac_latents,
                            barcodes=np.asarray(barcodes).astype(str), atac_barcodes=np.asarray(atac_barcodes).astype(str))


def write_json(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=str)


class RunRecorder:
    """Wall-clock time of named phases, peak RSS (process and children) and peak GPU memory (torch), written to runtime.json (scalability)"""

    def __init__(self, outdir):
        self.outdir, self.t0, self.phases = outdir, time.time(), {}

    def phase(self, name):
        recorder = self

        class _Phase:
            def __enter__(self_):
                self_.t = time.time()

            def __exit__(self_, *exc):
                recorder.phases[name] = recorder.phases.get(name, 0) + time.time() - self_.t
        return _Phase()

    def write(self, **extra):
        peak_gpu = None
        try:
            import torch
            if torch.cuda.is_available():
                peak_gpu = torch.cuda.max_memory_allocated() / 1e9
        except Exception:
            pass
        out = {'total_seconds': time.time() - self.t0, 'phases_seconds': self.phases,
               'peak_rss_gb_self': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
               'peak_rss_gb_children': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6,
               'peak_gpu_gb_torch': peak_gpu, 'hostname': os.uname()[1], 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
        out.update(extra)
        write_json(os.path.join(self.outdir, 'runtime.json'), out)


def common_argparser(description):
    from argparse import ArgumentParser
    parser = ArgumentParser(description=description)
    parser.add_argument('--source', required=True, choices=DATASETS + ['PFC_V1_Wang'])
    parser.add_argument('--target', required=True, choices=DATASETS + list(UNPAIRED_TARGETS), help='MDD, Cortex_Velmeshev: CLIP teachers of the native benchmark / the Fig. 4 students only')
    parser.add_argument('--rep', type=int, required=True, choices=list(REPLICATE_SEEDS), help='replicate: selects the split and the seed')
    parser.add_argument('--outdir', required=True, help='leaf directory <method_dir>/<target>/<source>/<rep>')
    parser.add_argument('--inputs_dir', default=INPUTS_DIR)
    return parser
