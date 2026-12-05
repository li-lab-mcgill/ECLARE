"""
Native-protocol runner: GLUE (Cao & Gao, Nat Biotechnol 2022), glue_env (scglue 0.4), trained on the target's own nuclei as two unpaired
datasets, as in the scglue tutorial for unpaired RNA + ATAC: SCGLUEModel (no use_obs_names; the pairing of paired targets is hidden by
renamed, independently shuffled barcodes), counts with NB likelihood, RNA 2000 HVGs + PCA 100, ATAC LSI 100, GRCh38 RNA-anchored
guidance graph, fit_SCGLUE defaults.
Inductive: PCA and LSI are fitted on the target training nuclei and applied unchanged to the target evaluation nuclei, which are then
encoded (encode_data) without having been seen in training.
--inference_dropout (user question 2026-11-09): the data encoders' Dropout modules (p=0.2, used in training) stay active when encoding the
evaluation nuclei (BatchNorm kept in inference mode, seeded), as for the KD-CLIP/ECLARE students; the dropout-free latents of the same
model are also saved (latents_target_eval_nodropout.npz).
"""
import os
import sys
import shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from io_utils import native_argparser, load_native, save_native, write_json, RunRecorder, SourceFittedPCA, SourceFittedLSI, gene_coords, parse_peaks, REPLICATE_SEEDS, attach_batch, resolve_batch_key

from itertools import chain
import torch
import scglue

parser = native_argparser('GLUE native-protocol runner')
parser.add_argument('--inference_dropout', action='store_true', help='keep the encoder dropout active when encoding the evaluation nuclei')
parser.add_argument('--batch_key', default=None, help="batch effects: GLUE's own batch correction (configure_dataset use_batch: batch-specific decoder "
                    "and batch-conditioned discriminator) with this label (donor / techbatch / synbatch; auto = synbatch, MDD techbatch, else donor)")
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)
scglue.config.FORCE_TERMINAL = False

with rec.phase('load'):
    data = load_native(args.target, args.rep, inputs_dir=args.inputs_dir)
    if args.batch_key:
        args.batch_key = resolve_batch_key(args.target, args.batch_key, args.inputs_dir)
        attach_batch(data, args.target, args.batch_key, args.inputs_dir)

## genes with GRCh38 coordinates only (guidance graph)
coords = gene_coords(args.inputs_dir)
genes = data['target_train']['rna'].var_names
genes = genes[genes.isin(coords.index)]
for part in ['target_train', 'target_eval']:
    data[part]['rna'] = data[part]['rna'][:, genes].copy()

with rec.phase('train'):
    rna, atac = data['target_train']['rna'], data['target_train']['atac']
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
    guidance = scglue.genomics.rna_anchored_guidance_graph(rna, atac)
    scglue.graph.check_graph(guidance, [rna, atac])
    ub = 'batch' if args.batch_key else None
    scglue.models.configure_dataset(rna, 'NB', use_highly_variable=True, use_layer='counts', use_rep='X_pca', use_batch=ub)
    scglue.models.configure_dataset(atac, 'NB', use_highly_variable=True, use_rep='X_lsi', use_batch=ub)
    guidance_hvf = guidance.subgraph(chain(rna.var.query('highly_variable').index, atac.var.query('highly_variable').index)).copy()
    tmpdir = os.path.join(args.outdir, 'glue_tmp')
    glue = scglue.models.fit_SCGLUE({'rna': rna, 'atac': atac}, guidance_hvf, init_kws={'random_seed': REPLICATE_SEEDS[args.rep]},
                                    fit_kws={'directory': tmpdir})

with rec.phase('embed'):
    ev = data['target_eval']
    rna_q, atac_q = prepare(ev['rna'], ev['atac'])
    if args.inference_dropout:
        seed = REPLICATE_SEEDS[args.rep]

        def encode(key, adata, k):
            """encode_data with only the encoder's Dropout modules in training mode (encode_data calls net.eval() first)"""
            net, orig_eval = glue.net, glue.net.eval

            def eval_keep_dropout():
                orig_eval()
                for mod in net.x2u[key].modules():
                    if isinstance(mod, torch.nn.Dropout):
                        mod.train()
                return net
            net.eval = eval_keep_dropout
            torch.manual_seed(seed + 17 * k)
            try:
                return glue.encode_data(key, adata)
            finally:
                del net.eval
        save_native(args.outdir, args.target, ev, encode('rna', rna_q, 0), encode('atac', atac_q, 1))
        from io_utils import save_latents
        save_latents(args.outdir, 'target_eval_nodropout', glue.encode_data('rna', rna_q), glue.encode_data('atac', atac_q), ev['rna'].obs_names,
                     atac_barcodes=ev['atac'].obs_names if args.target == 'MDD' else None)
    else:
        save_native(args.outdir, args.target, ev, glue.encode_data('rna', rna_q), glue.encode_data('atac', atac_q))

shutil.rmtree(tmpdir, ignore_errors=True)
write_json(os.path.join(args.outdir, 'info.json'), {
    'method': 'GLUE', 'mode': 'inductive', 'scglue': scglue.__version__, 'model': 'SCGLUEModel (unpaired), fit_SCGLUE defaults',
    'batch_correction': f"use_batch = {args.batch_key}" if args.batch_key else None,
    'embedding': 'encoder dropout active (p=0.2, seeded), BatchNorm in inference mode; dropout-off latents in *_nodropout.npz' if args.inference_dropout
                 else 'encode_data (inference mode, posterior mean)',
    'rna': '2000 HVG, PCA 100 (target training nuclei)', 'atac': 'LSI 100 (target training nuclei), all target peaks',
    'guidance': 'rna_anchored_guidance_graph, gencode v38 (GRCh38)', 'n_genes_with_coords': int(len(genes)),
    'n_hvf_peaks': int(atac.var['highly_variable'].sum()), 'n_train': {'rna': int(rna.n_obs), 'atac': int(atac.n_obs)}})
rec.write(n_train_rna=int(rna.n_obs), n_train_atac=int(atac.n_obs))
print('done', flush=True)
