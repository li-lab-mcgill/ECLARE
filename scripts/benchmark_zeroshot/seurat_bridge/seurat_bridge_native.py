"""
Native-protocol runner: Seurat v5 bridge integration (Hao et al., Nat Biotechnol 2024) in its intended setting: an scRNA-seq reference of
the target tissue (the target's own RNA nuclei), a multiome bridge (paired nuclei of the brain datasets other than the target; all four
for MDD; --n_bridge nuclei in total, the same number from each dataset) and an scATAC-seq query (the target evaluation ATAC nuclei).
Transductive for RNA: the target evaluation RNA nuclei are part of the reference (with a random subsample of target training RNA nuclei,
--n_train) and are embedded by their bridge representation (the reference's 'Bridge.reduc'); the query ATAC nuclei are mapped with
FindBridgeTransferAnchors + MapQuery into the same space ('ref.Bridge.reduc').
This wrapper (eclare_env) assembles the inputs with io_utils.load_native, runs seurat_bridge_native.R (seurat5_env), and stores the
latents with the original barcodes. Barcodes passed to R are renamed (rna_/atac_, bridge_<dataset>_) so that no pairing is visible.
"""
import os
import sys
import shutil
import subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from io_utils import native_argparser, load_native, reference_datasets, save_native, write_json, RunRecorder, parse_peaks

import json
import numpy as np
import pandas as pd
import anndata as ad
import h5py

parser = native_argparser('Seurat v5 bridge native-protocol runner')
parser.add_argument('--n_bridge', type=int, default=10000, help='bridge nuclei in total, split equally across reference datasets')
parser.add_argument('--n_train', type=int, default=20000, help='target training RNA nuclei in the reference (evaluation RNA nuclei are added)')
parser.add_argument('--rscript', default=os.path.expanduser('~/.conda/envs/seurat5_env/bin/Rscript'))
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)
refs = reference_datasets(args.target)
n_ref = int(np.ceil(args.n_bridge / len(refs)))

with rec.phase('load'):
    data = load_native(args.target, args.rep, refs=refs, n_train=args.n_train, n_ref=n_ref, inputs_dir=args.inputs_dir)
tr, ev = data['target_train'], data['target_eval']
indir = os.path.join(args.outdir, 'seurat_inputs')
os.makedirs(indir, exist_ok=True)
pk = parse_peaks(ev['atac'].var_names)
peak_names = (pk['chrom'] + ':' + pk['start'].astype(str) + '-' + pk['end'].astype(str)).values  # Signac format chr:start-end


def write(name, a, obs_names, peaks=False):
    out = ad.AnnData(X=a.X.astype(np.float32), obs=pd.DataFrame(index=pd.Index(obs_names, dtype=str)),
                     var=pd.DataFrame(index=pd.Index(peak_names if peaks else a.var_names, dtype=str)))
    out.write_h5ad(os.path.join(indir, f'{name}.h5ad'))


with rec.phase('prepare'):
    ev_rna_names = [f'rna_{b}' for b in ev['rna'].obs_names]
    write('reference_rna', ad.concat([tr['rna'], ev['rna']], merge='same'), list(tr['rna'].obs_names) + ev_rna_names)
    b_rna = ad.concat([data['refs'][s]['rna'] for s in refs], merge='same')
    b_atac = ad.concat([data['refs'][s]['atac'] for s in refs], merge='same')
    b_names = [f'bridge_{s}_{b}' for s in refs for b in data['refs'][s]['rna'].obs_names]
    write('bridge_rna', b_rna, b_names); write('bridge_atac', b_atac, b_names, peaks=True)
    ev_atac_names = [f'atac_{b}' for b in ev['atac'].obs_names]
    write('query_atac', ev['atac'], ev_atac_names, peaks=True)
    pd.Series(ev_rna_names).to_csv(os.path.join(indir, 'eval_rna.txt'), index=False, header=False)
    del data, b_rna, b_atac

with rec.phase('seurat'):
    cmd = [args.rscript, os.path.join(HERE, 'seurat_bridge_native.R'), '--dir', indir, '--outdir', args.outdir, '--rep', str(args.rep)]
    print(' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)

with h5py.File(os.path.join(args.outdir, 'seurat_latents.h5'), 'r') as f:
    dec = lambda x: np.array([b.decode() if isinstance(b, bytes) else str(b) for b in x])
    rna, atac = f['rna'][()], f['atac'][()]
    rna_bc, atac_bc = dec(f['rna_barcodes'][()]), dec(f['atac_barcodes'][()])
if rna.shape[0] != len(rna_bc):
    rna, atac = rna.T, atac.T
assert list(rna_bc) == ev_rna_names and list(atac_bc) == ev_atac_names, 'Seurat output rows differ from the evaluation nuclei'
save_native(args.outdir, args.target, ev, rna, atac)
os.remove(os.path.join(args.outdir, 'seurat_latents.h5'))
shutil.rmtree(indir, ignore_errors=True)
info = json.load(open(os.path.join(args.outdir, 'seurat_info.json')))
write_json(os.path.join(args.outdir, 'info.json'), dict(info, method='seurat_bridge', mode='transductive (RNA in reference), query ATAC mapped',
                                                       references=refs, n_bridge_per_dataset=n_ref, n_reference_rna=int(tr['rna'].n_obs + ev['rna'].n_obs)))
rec.write()
print('done', flush=True)
