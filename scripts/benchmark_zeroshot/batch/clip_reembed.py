"""
Zero-shot CLIP teacher on a modified target (batch effects synthetic-batch stress test): the harness teacher (teacher.pt of
clip_teacher_nat08111004/<target>/<source>/<rep>, trained on the source only) embeds the evaluation nuclei of the target read from the
current inputs ($ZS_INPUTS / --inputs_dir, e.g. zeroshot_inputs_synb<L> with technically perturbed target counts), with the teacher's own
source-fitted preprocessing (EclarePrep state) and source -> target shared features, dropout off (as clip_teacher).
  python clip_reembed.py --target T --source S --rep r --outdir <leaf> [--teacher_dir DIR]
"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'clip'))
from io_utils import native_argparser, native_splits, raw_path, save_native, write_json, RunRecorder, OUTPATH
from clip_prep import EclarePrep

import numpy as np
import pandas as pd
import anndata as ad
import torch
from eclare.models import CLIP

parser = native_argparser('re-embed the target evaluation nuclei with an existing harness CLIP teacher')
parser.add_argument('--teacher_dir', default=os.path.join(os.environ.get('TEACHER_ROOT', OUTPATH), 'clip_teacher_nat08111004'))
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

with rec.phase('load'):
    ck = torch.load(os.path.join(args.teacher_dir, args.target, args.source, str(args.rep), 'teacher.pt'), map_location='cpu', weights_only=False)
    prep = EclarePrep.from_state(ck['prep'])
    model = CLIP(n_peaks=int(prep.peak_keep.sum()), n_genes=int(prep.hvg.sum()), **ck['params'])
    model.load_state_dict(ck['state_dict']); model.to(device).eval()
    _, ev, _ = native_splits(args.target, args.rep, args.inputs_dir)
    X = {}
    for m, feats in [('rna', ck['genes']), ('atac', ck['peaks'])]:
        a = ad.read_h5ad(raw_path(args.target, m, args.inputs_dir), backed='r')
        sub = a[pd.Index(ev[m])].to_memory(); a.file.close()
        X[m] = (prep.rna if m == 'rna' else prep.atac)(sub[:, pd.Index(feats)].X)
        X[m + '_obs'] = sub.obs_names
        del sub

with rec.phase('embed'):
    @torch.no_grad()
    def embed(Xm, modality):
        return np.vstack([model(torch.from_numpy(Xm[i:i + 4096].toarray()).float().to(device), modality=modality)[0].cpu().numpy()
                          for i in range(0, Xm.shape[0], 4096)])
    evd = {'rna': ad.AnnData(obs=pd.DataFrame(index=X['rna_obs'])), 'atac': ad.AnnData(obs=pd.DataFrame(index=X['atac_obs']))}
    save_native(args.outdir, args.target, evd, embed(X['rna'], 0), embed(X['atac'], 1))

write_json(os.path.join(args.outdir, 'info.json'), {'method': 'CLIP teacher (zero-shot), re-embedded', 'teacher': os.path.join(args.teacher_dir, args.target, args.source, str(args.rep)),
                                                     'inputs_dir': args.inputs_dir, 'embedding': 'inference mode (dropout off)'})
rec.write()
print('done', flush=True)
