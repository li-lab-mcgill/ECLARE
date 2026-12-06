"""
Zero-shot benchmark runner: GLUE (Cao & Gao, Nat Biotechnol 2022), glue_env (scglue 0.4).
Trained on source training nuclei following the scglue tutorial (counts with NB likelihood; RNA: 2000 HVGs, PCA 100; ATAC: LSI 100;
GRCh38 RNA-anchored guidance graph), using the pairing of source nuclei (configure_dataset(use_obs_names=True), PairedSCGLUEModel),
with default training settings. Target nuclei are embedded with glue.encode_data after projecting them with the *source* PCA and LSI.
Target inputs are therefore in the same PCA/LSI space as the encoders' training inputs; the guidance graph uses a GRCh38 annotation
(gencode v38), matching the GRCh38 peaks.
"""
import os
import sys
import shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from io_utils import common_argparser, load_pair, save_latents, write_json, RunRecorder, SourceFittedPCA, SourceFittedLSI, gene_coords, parse_peaks, REPLICATE_SEEDS

from itertools import chain
import numpy as np
import scglue

parser = common_argparser('GLUE zero-shot runner')
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)
scglue.config.FORCE_TERMINAL = False

with rec.phase('load'):
    data = load_pair(args.source, args.target, args.rep, args.inputs_dir)

## genes with GRCh38 coordinates only (needed for the guidance graph), identically for all parts
coords = gene_coords(args.inputs_dir)
genes = data['source_train']['rna'].var_names
genes = genes[genes.isin(coords.index)]
for part in data:
    data[part]['rna'] = data[part]['rna'][:, genes].copy()

with rec.phase('train'):
    rna, atac = data['source_train']['rna'], data['source_train']['atac']
    pca = SourceFittedPCA(n_components=100, n_top_genes=2000).fit(rna.X)
    lsi = SourceFittedLSI(n_components=100, n_iter=15).fit(atac.X)

    def prepare(rna_, atac_):
        rna_.layers['counts'] = rna_.X.copy()
        rna_.obsm['X_pca'] = pca.transform(rna_.X)
        rna_.var['highly_variable'] = pca.hvg_mask
        rna_.var[['chrom', 'chromStart', 'chromEnd', 'strand']] = coords.loc[rna_.var_names, ['chrom', 'chromStart', 'chromEnd', 'strand']].values
        rna_.var['chromStart'] = rna_.var['chromStart'].astype(int); rna_.var['chromEnd'] = rna_.var['chromEnd'].astype(int)
        atac_.obsm['X_lsi'] = lsi.transform(atac_.X)
        pk = parse_peaks(atac_.var_names)
        atac_.var['chrom'], atac_.var['chromStart'], atac_.var['chromEnd'] = pk['chrom'].values, pk['start'].values, pk['end'].values
        return rna_, atac_

    rna, atac = prepare(rna, atac)
    guidance = scglue.genomics.rna_anchored_guidance_graph(rna, atac)  # propagates highly_variable from genes to linked peaks
    scglue.graph.check_graph(guidance, [rna, atac])
    scglue.models.configure_dataset(rna, 'NB', use_highly_variable=True, use_layer='counts', use_rep='X_pca', use_obs_names=True)
    scglue.models.configure_dataset(atac, 'NB', use_highly_variable=True, use_rep='X_lsi', use_obs_names=True)
    guidance_hvf = guidance.subgraph(chain(rna.var.query('highly_variable').index, atac.var.query('highly_variable').index)).copy()
    tmpdir = os.path.join(args.outdir, 'glue_tmp')
    glue = scglue.models.fit_SCGLUE({'rna': rna, 'atac': atac}, guidance_hvf, model=scglue.models.PairedSCGLUEModel,
                                    init_kws={'random_seed': REPLICATE_SEEDS[args.rep]}, fit_kws={'directory': tmpdir})

with rec.phase('embed'):
    for part in ['target_eval', 'source_heldout']:
        rna_q, atac_q = prepare(data[part]['rna'], data[part]['atac'])
        save_latents(args.outdir, part, glue.encode_data('rna', rna_q), glue.encode_data('atac', atac_q), rna_q.obs_names)

shutil.rmtree(tmpdir, ignore_errors=True)
write_json(os.path.join(args.outdir, 'info.json'), {
    'method': 'GLUE', 'scglue': scglue.__version__, 'model': 'PairedSCGLUEModel (source nuclei paired via obs_names), fit_SCGLUE defaults',
    'rna': '2000 HVG (source), PCA 100 (source loadings)', 'atac': 'LSI 100 (source IDF and singular vectors), all shared peaks',
    'guidance': 'rna_anchored_guidance_graph, gencode v38 (GRCh38)', 'n_genes_with_coords': int(len(genes)),
    'n_hvf_peaks': int(atac.var['highly_variable'].sum()), 'n_source_train': int(rna.n_obs)})
rec.write(n_source_train=int(rna.n_obs))
print('done', flush=True)
