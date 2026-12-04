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
from io_utils import UNPAIRED_TARGETS, common_argparser, load_pair, load_native_eval, save_latents, save_native, write_json, RunRecorder, normalize_log1p, seurat_hvg, REPLICATE_SEEDS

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
## degraded teachers (user request 2026-11-11; R3.1 noisy paired teacher data, R2.1/R3.3 source-only cell types); off by default
parser.add_argument('--shuffle_pairs', type=float, default=0.0, help='fraction of source training nuclei whose ATAC profile is swapped with '
                    'another nucleus of that fraction (corrupted pairing); 1 = no correct pair left')
parser.add_argument('--drop_celltypes', nargs='+', default=[], help='source training nuclei of these cell types are removed (teacher never '
                    'sees them)')
## confidently wrong teacher (2026-11-13; confidence proxies vs LOSO weights): structured but wrong pairs; off by default
parser.add_argument('--swap_celltypes', default='none', choices=['none', 'all', 'top2'], help='each source RNA nucleus of a swapped coarse class '
                    'is paired with a random ATAC nucleus of another class: all = cyclic derangement of every class present, top2 = the two '
                    'most abundant classes exchanged (other nuclei keep their true pair)')
## Theme H (2026-11-12): donor adversary on the SOURCE nuclei (the teacher never sees the target's donors); off by default
parser.add_argument('--batch_adv', type=float, default=0.0, help='DANN donor adversary on the source training nuclei: per-modality MLP classifier '
                    'of the source donor from the latent through a gradient-reversal layer (encoder gradient x -w)')
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)
seed = REPLICATE_SEEDS[args.rep]
torch.manual_seed(seed); rng = np.random.default_rng(seed)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

with rec.phase('load'):
    if args.target in UNPAIRED_TARGETS:  # teacher of the native MDD benchmark / Fig. 4 students: source parts only, target evaluation nuclei are unpaired (below)
        data = load_pair(args.source, args.target, args.rep, args.inputs_dir, parts=('source_train', 'source_heldout'))
        data['target_eval'] = load_native_eval(args.target, args.rep, data['source_train']['rna'].var_names, data['source_train']['atac'].var_names, args.inputs_dir)
    else:
        data = load_pair(args.source, args.target, args.rep, args.inputs_dir)

if args.drop_celltypes:  # source-only cell types withheld from the teacher (both modalities)
    keep = ~data['source_train']['rna'].obs['cell_type'].isin(args.drop_celltypes).values
    print(f'drop_celltypes {args.drop_celltypes}: {int((~keep).sum())} of {len(keep)} source training nuclei removed', flush=True)
    for m in ['rna', 'atac']:
        data['source_train'][m] = data['source_train'][m][keep].copy()
if args.shuffle_pairs > 0:  # corrupted pairing: ATAC profiles permuted among a random subset of source training nuclei
    srng = np.random.default_rng(seed + 991)
    n_src = data['source_train']['atac'].n_obs
    sub = np.sort(srng.choice(n_src, int(round(args.shuffle_pairs * n_src)), replace=False))
    order = np.arange(n_src); order[sub] = srng.permutation(sub)
    data['source_train']['atac'] = data['source_train']['atac'][order].copy()
    print(f'shuffle_pairs {args.shuffle_pairs}: {int((order != np.arange(n_src)).sum())} of {n_src} source pairs broken', flush=True)
swap_map = {}
if args.swap_celltypes != 'none':  # coarse classes of the dataset-specific labels; RNA of class c paired with ATAC of class swap_map[c]
    COARSE = [('Micro', ['Micro', 'Macro', 'immune', 'T SKAP1']), ('OPC', ['OPC']), ('Oligo', ['Oligo', 'COP']), ('Astro', ['Astro', 'RG']),
              ('Vasc', ['Endo', 'PC', 'Pericytes', 'VLMC', 'SMC', 'VSMC']),
              ('InN', ['Inhibitory', 'InN', 'IN-', 'VIP', 'SST', 'PVALB', 'ADARB2', 'LAMP5', 'TH']), ('ExN', ['Excitatory', 'EN', 'IPC', 'L2', 'L3', 'L5', 'L6'])]
    CYCLE = ['ExN', 'Oligo', 'InN', 'Astro', 'OPC', 'Micro', 'Vasc']  # neighbours in the cycle are different lineages
    coarse = np.array([next((n for n, ks in COARSE if any(c.startswith(k) for k in ks)), 'other')
                       for c in data['source_train']['rna'].obs['cell_type'].astype(str)])
    assert (coarse != 'other').all(), sorted(set(data['source_train']['rna'].obs['cell_type'][coarse == 'other']))
    present = [c for c in CYCLE if (coarse == c).any()]
    if args.swap_celltypes == 'all':
        swap_map = {c: present[(i + 1) % len(present)] for i, c in enumerate(present)}
    else:
        u, n_u = np.unique(coarse, return_counts=True); top = u[np.argsort(-n_u)][:2].tolist()
        swap_map = {top[0]: top[1], top[1]: top[0]}
    srng = np.random.default_rng(seed + 997)
    order = np.arange(len(coarse))
    for c, d in swap_map.items():
        i_c, i_d = np.flatnonzero(coarse == c), np.flatnonzero(coarse == d)
        order[i_c] = srng.choice(i_d, len(i_c), replace=True)
    data['source_train']['atac'] = data['source_train']['atac'][order].copy()
    data['source_train']['atac'].obs_names_make_unique()
    print(f'swap_celltypes {args.swap_celltypes}: {swap_map}; {int(np.isin(coarse, list(swap_map)).sum())} of {len(coarse)} source pairs '
          f'replaced; class sizes {dict(zip(*np.unique(coarse, return_counts=True)))}', flush=True)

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
    disc = None
    if args.batch_adv > 0:
        import torch.nn.functional as F

        class GradReverse(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, w):
                ctx.w = w
                return x.view_as(x)

            @staticmethod
            def backward(ctx, g):
                return -ctx.w * g, None
        codes, donors = np.unique(src_rna.obs['donor'].astype(str).values, return_inverse=True)[::-1]
        y_all = torch.as_tensor(codes, dtype=torch.long, device=device)  # rows of Xr / Xa (paired: one donor per nucleus)
        disc = torch.nn.ModuleDict({m: torch.nn.Sequential(torch.nn.Linear(args.num_units, 128), torch.nn.ReLU(), torch.nn.Linear(128, len(donors)))
                                    for m in ['rna', 'atac']}).to(device)
        print(f'batch_adv {args.batch_adv}: {len(donors)} source donors', flush=True)
    optimizer = torch.optim.AdamW(list(model.parameters()) + (list(disc.parameters()) if disc is not None else []), lr=0.001, weight_decay=0.01)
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
            if disc is not None:
                y = y_all[torch.as_tensor(idx, device=device)]
                loss = loss + 0.5 * (F.cross_entropy(disc['rna'](GradReverse.apply(zr, args.batch_adv)), y)
                                     + F.cross_entropy(disc['atac'](GradReverse.apply(za, args.batch_adv)), y))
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
    'shuffle_pairs': args.shuffle_pairs, 'drop_celltypes': args.drop_celltypes, 'swap_celltypes': args.swap_celltypes, 'swap_map': swap_map, 'batch_adv_source_donors': args.batch_adv,
    'preprocessing': 'RNA normalize_total+log1p, 10000 source HVGs; ATAC TF-IDF (source IDF)+normalize_total+log1p; per-feature scaling by source std, clip 10'})
rec.write(n_source_train=int(n))
print('done', flush=True)
