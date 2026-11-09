"""
Zero-shot benchmark runner: scButterfly (Cao et al., Nat Commun 2024), scbutterfly_env (scButterfly 0.0.9).
scButterfly-B (dual-aligned VAE translator) trained on paired source nuclei with the package's default architecture and training
schedule (Butterfly.construct_model / train_model defaults). Preprocessing follows scButterfly's data_preprocessing defaults, but is fitted
on source nuclei only and then applied to target nuclei (the package would otherwise fit it on all cells, target included):
  RNA: normalize_total (source median library size), log1p, 3000 HVGs (scanpy, source)
  ATAC: binarize, keep peaks detected in >= 0.5% of source nuclei, scButterfly TF-IDF (source IDF), divide by the source maximum
Embedding: the shared translator latent (posterior mean, 'mu'), reached from RNA through the RNA encoder and from ATAC through the
ATAC encoder (Translator.test_model), for target RNA and ATAC nuclei separately.
scButterfly keeps dense copies of its training matrices, so training uses a random subsample of source training nuclei (--n_train).
"""
import os
import sys
import shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from io_utils import common_argparser, load_pair, save_latents, write_json, RunRecorder, parse_peaks, REPLICATE_SEEDS

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import scanpy as sc
import torch
from scButterfly.butterfly import Butterfly

parser = common_argparser('scButterfly zero-shot runner')
parser.add_argument('--n_train', type=int, default=20000)
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)

with rec.phase('load'):
    data = load_pair(args.source, args.target, args.rep, args.inputs_dir)
src_rna, src_atac = data['source_train']['rna'], data['source_train']['atac']
rng = np.random.default_rng(REPLICATE_SEEDS[args.rep])
train_idx = np.sort(rng.choice(src_rna.n_obs, min(args.n_train, src_rna.n_obs), replace=False))
src_rna, src_atac = src_rna[train_idx].copy(), src_atac[train_idx].copy()

## ---- preprocessing fitted on source nuclei (scButterfly defaults)
lib = np.asarray(src_rna.X.sum(axis=1)).ravel()
target_sum = float(np.median(lib[lib > 0]))
def rna_lognorm(adata):
    a = ad.AnnData(X=sp.csr_matrix(adata.X, dtype=np.float32), obs=adata.obs[[]].copy(), var=pd.DataFrame(index=adata.var_names))
    sc.pp.normalize_total(a, target_sum=target_sum)
    sc.pp.log1p(a)
    return a
src_rna_p = rna_lognorm(src_rna)
sc.pp.highly_variable_genes(src_rna_p, n_top_genes=3000)
hvg = src_rna_p.var_names[src_rna_p.var['highly_variable'].values]

## peaks ordered by chromosome then position (scButterfly encodes ATAC chromosome by chromosome)
src_bin = (src_atac.X > 0).astype(np.float32).tocsr()
keep = np.asarray(src_bin.sum(axis=0)).ravel() >= np.ceil(0.005 * src_bin.shape[0])
peaks = src_atac.var_names[keep]
pk = parse_peaks(peaks)
order = np.lexsort((pk['start'].values, pk['chrom'].values))
peaks, pk = peaks[order], pk.iloc[order].reset_index(drop=True)
chrom_list = pk.groupby('chrom', sort=False).size().tolist()
peak_col = pd.Index(src_atac.var_names).get_indexer(peaks)
n_src = src_bin.shape[0]
idf = np.log(1 + n_src / np.asarray(src_bin[:, peak_col].sum(axis=0)).ravel()).astype(np.float32)
def atac_tfidf(X):
    Xb = (sp.csr_matrix(X)[:, peak_col] > 0).astype(np.float32).tocsr()
    tot = np.asarray(Xb.sum(axis=1)).ravel(); tot[tot == 0] = 1
    return (sp.diags(1 / tot) @ Xb @ sp.diags(idf)).tocsr()
src_tfidf = atac_tfidf(src_atac.X)
max_temp = float(src_tfidf.max())

def preprocess(rna, atac):
    r = rna_lognorm(rna)[:, hvg].copy()
    a = ad.AnnData(X=(atac_tfidf(atac.X) / max_temp).astype(np.float32), obs=atac.obs[[]].copy(), var=pd.DataFrame(index=peaks))
    a.var['chrom'] = pk['chrom'].values
    r.X = sp.csr_matrix(r.X, dtype=np.float32)
    return r, a

with rec.phase('train'):
    rna_p, atac_p = preprocess(src_rna, src_atac)
    butterfly = Butterfly()
    ids = list(range(rna_p.n_obs)); rng.shuffle(ids)
    n_val = int(0.2 * len(ids))
    butterfly.load_data(rna_p, atac_p, train_id=ids[n_val:], test_id=ids[:1], validation_id=ids[:n_val])
    butterfly.RNA_data_p, butterfly.ATAC_data_p, butterfly.is_processed = rna_p, atac_p, True  # preprocessing done above (source-fitted)
    butterfly.construct_model(chrom_list=chrom_list)
    tmpdir = os.path.join(args.outdir, 'scbutterfly_tmp'); os.makedirs(tmpdir, exist_ok=True)
    butterfly.train_model(output_path=tmpdir, seed=19193 + REPLICATE_SEEDS[args.rep])

m = butterfly.model
for net in [m.RNA_encoder, m.ATAC_encoder, m.translator]:
    net.eval()
device = next(m.translator.parameters()).device

@torch.no_grad()
def latent(X, kind):
    out = []
    for i in range(0, X.shape[0], 1024):
        x = torch.from_numpy(X[i:i + 1024].toarray()).float().to(device)
        enc = m.RNA_encoder(x) if kind == 'RNA' else m.ATAC_encoder(x)
        out.append(m.translator.test_model(enc, kind)[2].cpu().numpy())  # posterior mean of the shared translator latent
    return np.vstack(out)

with rec.phase('embed'):
    for part in ['target_eval', 'source_heldout']:
        r, a = preprocess(data[part]['rna'], data[part]['atac'])
        save_latents(args.outdir, part, latent(r.X, 'RNA'), latent(a.X, 'ATAC'), data[part]['rna'].obs_names)

shutil.rmtree(tmpdir, ignore_errors=True)
write_json(os.path.join(args.outdir, 'info.json'), {
    'method': 'scButterfly-B', 'settings': 'construct_model and train_model defaults (R2R/A2A pretrain 100 epochs, translator 200 epochs, patience 50, batch 64)',
    'n_train_nuclei': int(len(train_idx)), 'n_hvg': int(len(hvg)), 'n_peaks': int(len(peaks)), 'n_chrom_blocks': len(chrom_list),
    'embedding': 'translator latent posterior mean (128 dims), per modality', 'preprocessing': 'scButterfly defaults, fitted on source nuclei'})
rec.write(n_source_train=int(len(train_idx)))
print('done', flush=True)
