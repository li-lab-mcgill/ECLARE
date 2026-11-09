"""
Zero-shot benchmark runner: CLIP, the contrastive base model of the ECLARE teachers (eclare_env, GPU), trained within the harness like every
other method, i.e. on the same source training nuclei and features, with preprocessing statistics fitted on source nuclei only.
Model and loss are ECLARE's own (eclare.models.CLIP, eclare.losses_and_distances_utils.clip_loss), with the architecture of the published
Fig. 2a CLIP (256 units, 1 hidden layer, dropout 0.3) and ECLARE's teacher training settings (AdamW lr 1e-3, weight decay 0.01, batch 800,
100 epochs, default teacher temperature; as run_CLIP / clip_pass). Embedding: the L2-normalized latent of each modality (CLIP.forward).
Preprocessing follows ECLARE's setup functions (RNA: normalize_total, log1p, 10000 HVGs; ATAC: TF-IDF, normalize_total, log1p; then
per-feature scaling without centering, clipped at 10), with HVGs, IDF and scaling statistics taken from source training nuclei.
Why retrained rather than re-scored: the published CLIP models were trained in January 2025 on aligned files that were regenerated in
April 2025, so their exact inputs no longer exist (re-embedded latents matched the saved ones with median cosine 0.997 for some sources
but only 0.95 for others).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from io_utils import common_argparser, load_pair, load_native_eval, save_latents, save_native, write_json, RunRecorder, normalize_log1p, seurat_hvg, REPLICATE_SEEDS

import numpy as np
import scipy.sparse as sp
import torch
from eclare.models import CLIP
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clip_prep import EclarePrep, dense_rows
from eclare.losses_and_distances_utils import clip_loss

parser = common_argparser('CLIP zero-shot runner')
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--batch_size', type=int, default=800)
parser.add_argument('--num_units', type=int, default=256)
parser.add_argument('--n_hvg', type=int, default=10000)
parser.add_argument('--inference_dropout', action='store_true', help='target latents embedded with dropout active (p=0.3, seeded), as the published student validation')
parser.add_argument('--save_teacher', action='store_true', help='also save teacher.pt (model and source-fitted preprocessing) for the native-protocol students')
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)
seed = REPLICATE_SEEDS[args.rep]
torch.manual_seed(seed); rng = np.random.default_rng(seed)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

with rec.phase('load'):
    if args.target == 'MDD':  # teacher of the native MDD benchmark: source parts only, MDD evaluation nuclei are unpaired (below)
        data = load_pair(args.source, args.target, args.rep, args.inputs_dir, parts=('source_train', 'source_heldout'))
        data['target_eval'] = load_native_eval('MDD', args.rep, data['source_train']['rna'].var_names, data['source_train']['atac'].var_names, args.inputs_dir)
    else:
        data = load_pair(args.source, args.target, args.rep, args.inputs_dir)

## ---- ECLARE-style preprocessing, fitted on source training nuclei (clip_prep.EclarePrep; same formulas as the Fig. 2a run)
src_rna, src_atac = data['source_train']['rna'], data['source_train']['atac']
prep = EclarePrep().fit(src_rna.X, src_atac.X, n_hvg=args.n_hvg)

def inputs(part):
    return prep.rna(data[part]['rna'].X), prep.atac(data[part]['atac'].X)

with rec.phase('train'):
    Xr, Xa = inputs('source_train')
    params = {k: v['default'] for k, v in CLIP.get_hparams(context='teacher').items()}
    params.update(num_units=args.num_units, num_layers=1, dropout_p=0.3, decoder_loss=None)
    temperature = params['teacher_temperature']
    model = CLIP(n_peaks=Xa.shape[1], n_genes=Xr.shape[1], **params).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    n = Xr.shape[0]
    for epoch in range(args.epochs):
        model.train()
        perm, losses = rng.permutation(n), []
        for i in range(0, n, args.batch_size):
            idx = np.sort(perm[i:i + args.batch_size])
            r = dense_rows(Xr, idx, device)
            a = dense_rows(Xa, idx, device)
            zr, _ = model(r, modality=0)
            za, _ = model(a, modality=1)
            loss_atac, loss_rna = clip_loss(None, atac_latents=za, rna_latents=zr, temperature=temperature)
            loss = 0.5 * (loss_atac + loss_rna)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            losses.append(loss.item())
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f'epoch {epoch}: CLIP loss {np.mean(losses):.4f}', flush=True)

@torch.no_grad()
def embed(X, modality, dropout=False):
    model.eval()
    if dropout:  # only Dropout modules depend on the mode
        for mod in model.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.train()
        torch.manual_seed(seed + 17 * modality)
    return np.vstack([model(torch.from_numpy(X[i:i + 4096].toarray()).to(device), modality=modality)[0].cpu().numpy() for i in range(0, X.shape[0], 4096)])

with rec.phase('embed'):
    for part in ['target_eval', 'source_heldout']:
        r, a = inputs(part)
        if part == 'target_eval':
            save_native(args.outdir, args.target, data[part], embed(r, 0, args.inference_dropout), embed(a, 1, args.inference_dropout))
        else:
            save_latents(args.outdir, part, embed(r, 0), embed(a, 1), data[part]['rna'].obs_names)

if args.save_teacher:  # teacher of KD-CLIP / ECLARE students: features are the source->target shared features, in target names
    torch.save({'state_dict': model.state_dict(), 'params': params, 'prep': prep.state(), 'source': args.source, 'target': args.target, 'rep': args.rep,
                'genes': np.asarray(data['source_train']['rna'].var_names), 'peaks': np.asarray(data['source_train']['atac'].var_names)},
               os.path.join(args.outdir, 'teacher.pt'))

write_json(os.path.join(args.outdir, 'info.json'), {
    'method': 'CLIP (ECLARE teacher base model, trained in the harness)', 'architecture': f'{args.num_units} units, 1 layer, dropout 0.3',
    'training': f'AdamW lr 1e-3 wd 0.01, batch {args.batch_size}, {args.epochs} epochs, teacher temperature {temperature:.4f} (raw parameter, as clip_pass)',
    'n_genes': int(Xr.shape[1]), 'n_peaks': int(Xa.shape[1]), 'n_source_train': int(n),
    'preprocessing': 'RNA normalize_total+log1p, 10000 source HVGs; ATAC TF-IDF (source IDF)+normalize_total+log1p; per-feature scaling by source std, clip 10'})
rec.write(n_source_train=int(n))
print('done', flush=True)
