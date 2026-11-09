"""
Native-protocol benchmark: KD-CLIP (one teacher, --source) and ECLARE (all other brain datasets as teachers) students, trained on the
target's own nuclei with their pairing hidden, then embedding the target evaluation nuclei (eclare_env, GPU).
Teachers: CLIP models trained in the harness on paired source nuclei (clip_zs.py --save_teacher), each fed the target nuclei in its own
source-fitted feature view. Student: eclare.models.CLIP on the target's own features (ECLARE preprocessing fitted on target training nuclei).
Loss, as eclare_pass (src/eclare/run_utils.py) with eclare.losses_and_distances_utils.Knowledge_distillation_fn (unpaired mode):
  total = lambda * KD (teacher-weighted KL between student and teacher RNA-ATAC similarity distributions)
          + (1 - lambda) * OT-CLIP (student cross-entropy towards the teachers' optimal-transport matches), alignment loss rescaled once
          before training so that both terms start on the same scale (align_loss_scale, as run_ECLARE).
RNA and ATAC batches are drawn independently (different nuclei), as for unpaired data.
--inference_dropout keeps dropout active when embedding, as in the published Fig. 2b/2c validation (user decision 2026-11-08).
Hyperparameters as logged for the published Fig. 2b students: 256 units, 2 layers, dropout 0.3, lambda 0.1, fixed temperatures (1),
batch 800, 10 epochs; teacher weighting 'batch' (one weight per teacher and batch). No MLflow; embedding in eval mode.
"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'clip'))
from io_utils import native_argparser, load_native, reference_datasets, save_latents, write_json, RunRecorder, raw_path, REPLICATE_SEEDS, OUTPATH
from clip_prep import EclarePrep, dense_rows

import numpy as np
import pandas as pd
import anndata as ad
import torch
from eclare.models import CLIP
from eclare.losses_and_distances_utils import Knowledge_distillation_fn

parser = native_argparser('KD-CLIP / ECLARE native student')
parser.add_argument('--teacher_dir', required=True, help='method directory of the teachers: <dir>/<target>/<source>/<rep>/teacher.pt')
parser.add_argument('--epochs', type=int, default=10)
parser.add_argument('--batch_size', type=int, default=800)
parser.add_argument('--distil_lambda', type=float, default=0.1)
parser.add_argument('--num_units', type=int, default=256)
parser.add_argument('--num_layers', type=int, default=2)
parser.add_argument('--dropout_p', type=float, default=0.3)
parser.add_argument('--n_top_peaks', type=int, default=100000)
parser.add_argument('--inference_dropout', action='store_true', help='keep dropout active when embedding the evaluation nuclei (as the published '
                    'Fig. 2b/2c validation, whose student was left in training mode); dropout-free latents are also saved (*_nodropout.npz)')
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)
seed = REPLICATE_SEEDS[args.rep]
torch.manual_seed(seed); rng = np.random.default_rng(seed)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
teachers = reference_datasets(args.target, args.source)

with rec.phase('load'):
    data = load_native(args.target, args.rep)
    tr, ev = data['target_train'], data['target_eval']
    ## student: target's own features, ECLARE preprocessing fitted on target training nuclei
    prep = EclarePrep().fit(tr['rna'].X, tr['atac'].X, n_hvg=10000, n_top_peaks=args.n_top_peaks)
    S = {'rna': prep.rna(tr['rna'].X), 'atac': prep.atac(tr['atac'].X)}
    S_eval = {'rna': prep.rna(ev['rna'].X), 'atac': prep.atac(ev['atac'].X)}
    ## teachers: same nuclei, each in its own source-fitted feature view (rows aligned with the student's training rows)
    full = {m: ad.read_h5ad(raw_path(args.target, m, args.inputs_dir)) for m in ['rna', 'atac']}
    orig = {m: pd.Index([b.split('_', 1)[1] for b in tr[m].obs_names]) for m in ['rna', 'atac']}
    T, models = {}, {}
    for s in teachers:
        ck = torch.load(os.path.join(args.teacher_dir, args.target, s, str(args.rep), 'teacher.pt'), map_location='cpu', weights_only=False)
        tprep = EclarePrep.from_state(ck['prep'])
        model = CLIP(n_peaks=int(tprep.peak_keep.sum()), n_genes=int(tprep.hvg.sum()), **ck['params'])
        model.load_state_dict(ck['state_dict']); model.to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        models[s] = model
        T[s] = {'rna': tprep.rna(full['rna'][orig['rna'], pd.Index(ck['genes'])].X),
                'atac': tprep.atac(full['atac'][orig['atac'], pd.Index(ck['peaks'])].X)}
    del full

## held-out 5% of training nuclei per modality for the alignment-loss scale (as run_ECLARE's validation pass)
idx = {m: rng.permutation(S[m].shape[0]) for m in ['rna', 'atac']}
n_val = {m: max(args.batch_size, int(0.05 * S[m].shape[0])) for m in ['rna', 'atac']}
val_idx = {m: idx[m][:n_val[m]] for m in idx}
train_idx = {m: idx[m][n_val[m]:] for m in idx}

T1 = float(np.log(np.expm1(1.)))  # softplus(T1) = 1: fixed temperatures, as --fixed_temperatures
student = CLIP(n_peaks=S['atac'].shape[1], n_genes=S['rna'].shape[1], num_units=args.num_units, num_layers=args.num_layers,
               dropout_p=args.dropout_p, decoder_loss=None).to(device)
kd = Knowledge_distillation_fn(device=device, paired=False, student_temperature=T1, teacher_temperature=T1, weights_temperature=T1,
                               weigh_distil_by_align_type='batch', learn_temperatures=False, align_teacher_weighting='argmax')
optimizer = torch.optim.AdamW(list(student.parameters()) + list(kd.parameters()), lr=1e-3, weight_decay=0.01)
dense = lambda X, i: dense_rows(X, np.sort(i), device)


def batch_losses(ir, ia):
    """eclare_pass for one pair of (unpaired) RNA and ATAC batches"""
    ir, ia = np.sort(ir), np.sort(ia)
    zr, _ = student(dense(S['rna'], ir), modality=0)
    za, _ = student(dense(S['atac'], ia), modality=1)
    distil, distil_T, align, align_T, off, off_T = [], [], [], [], [], []
    for s in teachers:
        with torch.no_grad():
            tr_, _ = models[s](dense(T[s]['rna'], ir), modality=0)
            ta_, _ = models[s](dense(T[s]['atac'], ia), modality=1)
        d, dT, a, aT, o, oT = kd(zr, za, tr_.detach(), ta_.detach(), 'teacher')
        distil.append(d); distil_T.append(dT); align.append(a); align_T.append(aT); off.append(o); off_T.append(oT)
    distil, distil_T, align, align_T, off, off_T = map(torch.stack, [distil, distil_T, align, align_T, off, off_T])
    mean_distil, w, w_T = kd.distil_loss_weighting(distil, distil_T, off - align, off_T - align_T)
    _, _, align_student, _, _, _ = kd(zr, za, tr_.detach(), ta_.detach(), 'student')
    return mean_distil, align_student, w.mean(1).detach().cpu().numpy()


def batches(index, rng_):
    r, a = rng_.permutation(index['rna']), rng_.permutation(index['atac'])
    n = min(len(r), len(a)) // args.batch_size
    for b in range(n):
        yield r[b * args.batch_size:(b + 1) * args.batch_size], a[b * args.batch_size:(b + 1) * args.batch_size]

with rec.phase('train'):
    ## alignment-loss scale from the held-out training nuclei, before training (run_ECLARE)
    with torch.no_grad():
        d_sum, a_sum, nb = 0.0, 0.0, 0
        for ir, ia in batches(val_idx, np.random.default_rng(seed)):
            dl, al, _ = batch_losses(ir, ia); d_sum += dl.item(); a_sum += al.item(); nb += 1
    kd.align_loss_scale = (d_sum / nb) / (a_sum / nb)
    print(f'align_loss_scale = {kd.align_loss_scale:.4f}', flush=True)
    log = []
    for epoch in range(args.epochs):
        student.train()
        tot, dsum, asum, wsum, nb = 0.0, 0.0, 0.0, 0.0, 0
        for ir, ia in batches(train_idx, rng):
            dl, al, w = batch_losses(ir, ia)
            loss = args.distil_lambda * dl + (1 - args.distil_lambda) * al
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            tot += loss.item(); dsum += dl.item(); asum += al.item(); wsum = wsum + w; nb += 1
        log.append({'epoch': epoch, 'loss': tot / nb, 'distil': dsum / nb, 'align': asum / nb, **{f'w_{s}': float(x) for s, x in zip(teachers, wsum / nb)}})
        print(log[-1], flush=True)
    pd.DataFrame(log).to_csv(os.path.join(args.outdir, 'training_log.csv'), index=False)

@torch.no_grad()
def embed(X, modality, dropout=False):
    """encoder outputs; with dropout=True only the Dropout modules are in training mode (the model has no other train/eval-dependent
    layers), with a fixed seed so that the stochastic latents are reproducible"""
    student.eval()
    if dropout:
        for mod in student.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.train()
        torch.manual_seed(seed + 17 * modality)
    return np.vstack([student(torch.from_numpy(X[i:i + 4096].toarray()).float().to(device), modality=modality)[0].cpu().numpy() for i in range(0, X.shape[0], 4096)])

with rec.phase('embed'):
    rna_bc, atac_bc = ev['rna'].obs_names, ev['atac'].obs_names
    atac_bc = None if args.target != 'MDD' else atac_bc
    save_latents(args.outdir, 'target_eval', embed(S_eval['rna'], 0, args.inference_dropout), embed(S_eval['atac'], 1, args.inference_dropout), rna_bc, atac_barcodes=atac_bc)
    if args.inference_dropout:  # dropout-free latents kept for comparison (not scored by the driver)
        save_latents(args.outdir, 'target_eval_nodropout', embed(S_eval['rna'], 0), embed(S_eval['atac'], 1), rna_bc, atac_barcodes=atac_bc)

write_json(os.path.join(args.outdir, 'info.json'), {
    'method': 'KD-CLIP' if args.source else 'ECLARE', 'teachers': teachers, 'teacher_dir': args.teacher_dir, 'mode': 'inductive',
    'embedding': 'dropout active at inference (p=%.2f, seeded), as the published validation' % args.dropout_p if args.inference_dropout else 'inference mode (dropout off)',
    'settings': vars(args), 'n_genes': int(S['rna'].shape[1]), 'n_peaks': int(S['atac'].shape[1]),
    'n_train': {m: int(len(train_idx[m])) for m in train_idx}, 'align_loss_scale': float(kd.align_loss_scale)})
rec.write()
print('done', flush=True)
