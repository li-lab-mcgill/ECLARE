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
--inference_dropout keeps dropout active when embedding, as in the published Fig. 2b/2c validation.
Hyperparameters as logged for the published Fig. 2b students: 256 units, 2 layers, dropout 0.3, lambda 0.1, fixed temperatures (1),
batch 800, 10 epochs; teacher weighting 'batch' (one weight per teacher and batch). No MLflow; embedding in eval mode.
Training-regime options (students that mix modalities with dropout off at inference; loss ablation / label-free selection), all off
by default (= the published regime):
  --temperature T       fixed softplus temperature of student and teacher logits (logit scale exp(1/T); published T = 1, scale e)
  --learn_temperature   student temperature learned (initialised at T), as learn_temperatures=True in run_ECLARE
  --teacher_dropout     teachers' dropout active while they produce the similarity matrices / OT plans (published: eval mode, off)
  --intra_negatives     OT-CLIP alignment whose softmax also contains the other nuclei of the anchor's own modality (self excluded)
  --joint_kd            KD over the joint similarity distributions (each nucleus vs all other nuclei of the RNA + ATAC batches, both
                        modalities), instead of the cross-modal RNA-ATAC block only
  --monitor             per-epoch geometry of the evaluation nuclei (dropout off; ground-truth pairs used for monitoring only)
  --save_dropout_latents  also save dropout-on latents (latents_target_eval_dropout.npz)
  --mmd_weight w        + w * multi-scale RBF MMD between the student's RNA and ATAC batch embeddings (--mmd_sigmas, unit-sphere
                        Euclidean bandwidths 0.02-0.2): a label- and pairing-free overlap term at the scale of within-cluster distances
  --mmd_clean           the MMD is computed on a dropout-free forward pass (train-mode embeddings carry dropout noise that already mixes
                        the modalities, so losses on them never see the inference geometry)
Teacher-ensemble options (SCENA-style ensembling of the teachers; teacher ensembling), all off by default:
  --ot_ensemble argmax  OT-CLIP target = OT plan of the teacher with the lowest transport cost in the batch (default, as published)
                softmax the teachers' OT pseudo-labels weighted (= the average OT plan); weights softmax(1 - cost) or --teacher_weights
                fused   one OT plan on the consensus similarity sum_t w_t z(C_t) (C_t standardised within the batch; SCENA_average when
                        the weights are uniform, SCENA_ridge with stacked weights)
                fixed   OT plan of one teacher (--ot_ensemble fixed --ot_teacher S) in every batch
                published  as the published (January-April 2025) training code: its accumulation loop kept only the last teacher of the
                        loop (teacher order of the published Fig. 2b runs, PUBLISHED_LAST_TEACHER; MDD: PFC_Zhu)
  --kd_ensemble mixture KD towards the teachers' distributions, weighted mixture (default: ECLARE's confidence weights, uniform within 1%)
                fused   KD towards softmax(e * sum_t w_t C_t): log-linear pooling of the teachers' distributions (pre-softmax fusion)
  --teacher_weights conf (default: ECLARE's own weights; uniform for fused modes) | uniform | loso | triad | oracle (fixed weights per
                        teacher from ensemble_diagnostics.py, weights_<target>_<rep>.json in --weights_dir; oracle uses the target pairing
                        and is an upper bound only)
  --teachers S[:rep] .. explicit teacher list (default: the other brain datasets, replicate --rep), e.g. teacher subsets, or several
                        seeds of one source (teacher multiplicity without data diversity)
  --teacher_dirs S=dir  load teacher S from another teacher directory (e.g. teachers trained on corrupted pairs, teacher data quality)
"""
import os
import sys
import json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'clip'))
from io_utils import UNPAIRED_TARGETS, native_argparser, load_native, reference_datasets, save_latents, write_json, RunRecorder, raw_path, REPLICATE_SEEDS, OUTPATH, attach_batch, resolve_batch_key
from clip_prep import EclarePrep, dense_rows

import numpy as np
import pandas as pd
import anndata as ad
import torch
import torch.nn.functional as F
from eclare.models import CLIP
from eclare.losses_and_distances_utils import Knowledge_distillation_fn
from ot import solve as ot_solve

parser = native_argparser('KD-CLIP / ECLARE native student')
parser.add_argument('--teacher_dir', required=True, help='method directory of the teachers: <dir>/<target>/<source>/<rep>/teacher.pt')
parser.add_argument('--epochs', type=int, default=10, help='training epochs (manuscript: 10; Fig. 3 students: 4 on the full MDD pool)')
parser.add_argument('--batch_size', type=int, default=800, help='nuclei per RNA batch and per ATAC batch (drawn independently)')
parser.add_argument('--distil_lambda', type=float, default=0.1, help='weight of the KD term; the OT-CLIP alignment term gets 1 - lambda (manuscript: 0.1)')
parser.add_argument('--num_units', type=int, default=256, help='width of the student encoders')
parser.add_argument('--num_layers', type=int, default=2, help='depth of the student encoders')
parser.add_argument('--final_activation', default='relu', choices=['relu', 'none'], help="final student encoder activation: 'relu' (published) or 'none' (linear output before L2)")
parser.add_argument('--dropout_p', type=float, default=0.3, help='dropout of the student encoders during training (revised setting: 0, with --mmd_weight)')
parser.add_argument('--n_top_peaks', type=int, default=100000, help='most accessible peaks of the training nuclei kept by the student preprocessing')
parser.add_argument('--inference_dropout', action='store_true', help='keep dropout active when embedding the evaluation nuclei (as the published '
                    'Fig. 2b/2c validation, whose student was left in training mode); dropout-free latents are also saved (*_nodropout.npz)')
parser.add_argument('--temperature', type=float, default=1.0, help='fixed softplus temperature T of student and teacher logits (scale exp(1/T))')
parser.add_argument('--learn_temperature', action='store_true', help='learn the student temperature (initialised at --temperature) instead of keeping it fixed')
parser.add_argument('--teacher_dropout', action='store_true', help="keep the teachers' dropout active while they score the batches (default: teachers in eval mode)")
parser.add_argument('--intra_negatives', action='store_true', help="OT-CLIP softmax also over the other nuclei of the anchor's own modality (self excluded)")
parser.add_argument('--joint_kd', action='store_true', help='KD over the joint RNA + ATAC similarity distributions instead of the cross-modal block only')
parser.add_argument('--monitor', action='store_true', help='log the dropout-free geometry of the evaluation nuclei after each epoch (pairs used for monitoring only)')
parser.add_argument('--save_dropout_latents', action='store_true', help='also save evaluation latents embedded with dropout on (latents_target_eval_dropout.npz)')
parser.add_argument('--save_all_latents', action='store_true', help='also embed every target nucleus (training + evaluation) and save '
                    'latents_target_all[_nodropout].npz with original barcodes, RNA and ATAC listed separately (downstream GRN validation)')
parser.add_argument('--mmd_weight', type=float, default=0.0, help='weight of a multi-scale RBF MMD between the student RNA and ATAC batch '
                    'embeddings (label- and pairing-free overlap term), added to the loss; 0 = off')
parser.add_argument('--mmd_sigmas', type=float, nargs='+', default=[0.02, 0.05, 0.1, 0.2], help='RBF bandwidths (Euclidean, unit sphere)')
parser.add_argument('--mmd_clean', action='store_true', help='compute the MMD on a second, dropout-free forward pass of the same batches '
                    '(train-mode embeddings are dropout-noised, which hides the inference geometry from any loss)')
parser.add_argument('--ot_ensemble', default='argmax', choices=['argmax', 'softmax', 'fused', 'fixed', 'published'], help="how teachers give the OT-CLIP targets: argmax (lowest transport cost per batch), softmax (average plan), fused (one plan on the weighted consensus of the teachers' similarities), fixed (--ot_teacher), published (last teacher of the 2025 code)")
parser.add_argument('--ot_teacher', default=None, help="--ot_ensemble fixed: the teacher whose OT plan is used in every batch")
parser.add_argument('--fuse_raw', action='store_true', help='--ot_ensemble fused on the weighted mean of the raw cosine matrices instead of '
                    'the batch-standardised ones (a collapsed teacher then adds ~0 instead of amplified noise)')
parser.add_argument('--kd_ensemble', default='mixture', choices=['mixture', 'fused'], help="KD target: mixture of the teachers' distributions, or fused (distribution of their weighted similarities)")
parser.add_argument('--teacher_weights', default='conf', choices=['conf', 'uniform', 'loso', 'triad', 'oracle'], help='teacher weights: conf (ECLARE confidence weights), uniform, or fixed weights loso / triad / oracle read from --weights_dir')
parser.add_argument('--weights_dir', default=os.path.join(OUTPATH, 'student_regime', 'ensemble_diag'), help='folder of weights_<target>_<rep><tag>.json (students/ensemble_diagnostics.py)')
parser.add_argument('--weights_tag', default='', help='suffix of the weights file (weights_<target>_<rep><tag>.json), e.g. _deg_<S>')
parser.add_argument('--teachers', nargs='+', default=None, help='teacher list S or S:rep (default: reference datasets, replicate --rep)')
parser.add_argument('--teacher_dirs', nargs='+', default=[], help='S=dir: teacher S loaded from dir/<target>/S/<rep>/teacher.pt')
parser.add_argument('--drop_train_celltypes', nargs='+', default=[], help='target training nuclei of these cell types are removed from the '
                    "student's training data of --drop_train_modality (composition mismatch); evaluation nuclei unchanged")
parser.add_argument('--drop_train_modality', default='atac', choices=['rna', 'atac', 'both'], help='modality whose training nuclei lose --drop_train_celltypes')
parser.add_argument('--max_train_cells', type=int, default=0, help='scaling sweep (scalability): keep a random subset of at most this '
                    'many target training nuclei per modality (seeded by the replicate); 0 = all (default)')
## batch effects: explicit batch-correction objectives on the student (off by default = published method)
parser.add_argument('--batch_key', default='auto', help="batch label of the target nuclei for --batch_adv / --batch_mmd: donor, or a column of "
                    "$ZS_INPUTS/batch_labels (techbatch, chemistry, synbatch); auto = synbatch if present, MDD techbatch, else donor")
parser.add_argument('--batch_adv', type=float, default=0.0, help='DANN batch adversary: per-modality MLP classifier of the batch label from the '
                    'L2-normalised latent, trained through a gradient-reversal layer (classifier: full gradient; encoder: gradient x -w)')
parser.add_argument('--batch_mmd', type=float, default=0.0, help='weight of a within-modality batch MMD: multi-scale RBF MMD (--mmd_sigmas) between the '
                    'nuclei of each batch label in the minibatch and the other nuclei of that modality, mean over labels with >= 8 nuclei')
## downstream use of harness students (one model family for benchmarks and downstream analyses)
parser.add_argument('--save_model', action='store_true', help='save student.pt: encoder weights, CLIP hyperparameters, the student preprocessing '
                    '(EclarePrep state) and the target feature names, so that any target nucleus can be embedded later (downstream/harness_student.py)')
parser.add_argument('--package_inputs', default=None, help='package Fig. 4 inputs instead of the harness ones : '
                    'the CLIP teachers of this package job ($OUTPATH/<job>/<target>/<source>/0/model_uri.txt, e.g. clip_cortex_velmeshev_25165730) '
                    'fed the package feature files aligned to their source ($DATAPATH/<target>/{rna,atac}_<G>_by_<P>_aligned_source_<source>.h5ad), '
                    'and a student on the package feature files (--package_student_features), all used as stored (preprocessed offline, '
                    'no EclarePrep); nuclei, splits and every other setting as the harness')
parser.add_argument('--package_student_features', default='9584_by_66620', help='<G>_by_<P> of the package student feature files')
parser.add_argument('--mdd_pool', default='train', choices=['train', 'all'], help="MDD training nuclei: the benchmark's 40,000-nucleus pool "
                    "per modality (default) or every nucleus outside the evaluation set (downstream students; evaluation nuclei stay held out)")
parser.add_argument('--val_every', type=int, default=0, help='validation pass every N epochs on the 5%% held-out training nuclei (the nuclei of the alignment-loss scale): '
                    'the training loss (same weights) on fixed batches, student in eval mode, no gradients -> val_loss / val_distil / val_align / val_mmd in training_log.csv; 0 = off')
parser.add_argument('--save_epochs', type=int, nargs='*', default=[], help='epochs (1-based) after which the evaluation-nuclei latents are saved as latents_target_eval_ep<E>.npz '
                    '(dropout-free embedding; scored later by score_epoch_snapshots.py)')
parser.add_argument('--student_seed', type=int, default=None, help='seed of the student (initialisation, batch order, held-out scale nuclei, '
                    'dropout draws) instead of the replicate seed; splits and teachers stay those of --rep (several students per replicate)')
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)
seed = REPLICATE_SEEDS[args.rep] if args.student_seed is None else int(args.student_seed)
torch.manual_seed(seed); rng = np.random.default_rng(seed)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
## last teacher of the published runs' loop (training-log column order of eclare_16101728 / eclare_mdd_19154717), whose OT plan alone
## entered the published OT-CLIP term
PUBLISHED_LAST_TEACHER = {'DLPFC_Anderson': 'Midbrain_Adams', 'DLPFC_Ma': 'PFC_Zhu', 'Midbrain_Adams': 'DLPFC_Ma', 'PFC_Zhu': 'DLPFC_Anderson',
                          'MDD': 'PFC_Zhu'}
if args.ot_ensemble == 'published':
    args.ot_ensemble, args.ot_teacher = 'fixed', PUBLISHED_LAST_TEACHER[args.target]
## teachers: name -> (source dataset, teacher replicate, teacher directory)
alt_dirs = dict(x.split('=', 1) for x in args.teacher_dirs)
tspec = {}
for t in (args.teachers or reference_datasets(args.target, args.source)):
    s, tr_rep = (t.split(':')[0], int(t.split(':')[1])) if ':' in t else (t, args.rep)
    name = s if (args.teachers is None or sum(x.split(':')[0] == s for x in args.teachers) == 1) else f'{s}#{tr_rep}'
    tspec[name] = (s, tr_rep, alt_dirs.get(s, args.teacher_dir))
teachers = list(tspec)
W = None  # fixed teacher weights of the mixture / softmax modes (None: ECLARE's own weighting)
if args.teacher_weights == 'uniform':
    W = torch.full((len(teachers),), 1 / len(teachers), device=device)
elif args.teacher_weights != 'conf':
    wj = json.load(open(os.path.join(args.weights_dir, f'weights_{args.target}_{args.rep}{args.weights_tag}.json')))[args.teacher_weights]
    W = torch.tensor([wj[tspec[t][0]] for t in teachers], dtype=torch.float32, device=device)
    W = W / W.sum()
Wf = W if W is not None else torch.full((len(teachers),), 1 / len(teachers), device=device)  # weights of the fused modes
print('teachers:', {t: tspec[t] for t in teachers}, '| weights:', None if W is None else [round(float(x), 4) for x in W], flush=True)

with rec.phase('load'):
    data = load_native(args.target, args.rep, mdd_pool=args.mdd_pool)
    tr, ev = data['target_train'], data['target_eval']
    if args.drop_train_celltypes:  # composition mismatch between the modalities' training nuclei
        for m in (['rna', 'atac'] if args.drop_train_modality == 'both' else [args.drop_train_modality]):
            keep = ~tr[m].obs['cell_type'].isin(args.drop_train_celltypes).values
            print(f'drop_train_celltypes ({m}): {int((~keep).sum())} of {len(keep)} training nuclei removed', flush=True)
            tr[m] = tr[m][keep].copy()
    if args.max_train_cells:  # scaling sweep: subsample the training nuclei (separate generator: other draws unchanged)
        srng = np.random.default_rng(seed + 31)
        for m in ['rna', 'atac']:
            n = tr[m].shape[0]
            if n > args.max_train_cells:
                tr[m] = tr[m][np.sort(srng.choice(n, args.max_train_cells, replace=False))].copy()
        print('max_train_cells:', {m: tr[m].shape[0] for m in ['rna', 'atac']}, flush=True)
    if args.package_inputs:  # package feature files, rows looked up by barcode (same nuclei and splits as the harness)
        import scipy.sparse as sp
        pkg_dir = os.path.join(os.environ['DATAPATH'], args.target)
        orig_tr = {m: pd.Index([b.split('_', 1)[1] for b in tr[m].obs_names]) for m in ['rna', 'atac']}

        def pkg_rows(fname, names_list):
            a = ad.read_h5ad(os.path.join(pkg_dir, fname))
            pos = pd.Index(a.obs_names.astype(str))
            out = []
            for names in names_list:
                idx = pos.get_indexer(pd.Index(names).astype(str))
                assert (idx >= 0).all(), f'{fname}: {int((idx < 0).sum())} of {len(idx)} nuclei missing'
                out.append(sp.csr_matrix(a.X[idx], dtype=np.float32))
            return out, a.var_names.astype(str).tolist()
    ## student: target's own features, ECLARE preprocessing fitted on target training nuclei (or the package feature files as stored)
    if args.package_inputs:
        prep, S, S_eval, student_features = None, {}, {}, {}
        for m, key in [('rna', 'genes'), ('atac', 'peaks')]:
            (S[m], S_eval[m]), student_features[key] = pkg_rows(f'{m}_{args.package_student_features}.h5ad', [orig_tr[m], ev[m].obs_names])
        print('package student features:', {m: S[m].shape for m in S}, flush=True)
    else:
        prep = EclarePrep().fit(tr['rna'].X, tr['atac'].X, n_hvg=10000, n_top_peaks=args.n_top_peaks)
        student_features = {'genes': tr['rna'].var_names.astype(str).tolist(), 'peaks': tr['atac'].var_names.astype(str).tolist()}  # prep input columns
        S = {'rna': prep.rna(tr['rna'].X), 'atac': prep.atac(tr['atac'].X)}
        S_eval = {'rna': prep.rna(ev['rna'].X), 'atac': prep.atac(ev['atac'].X)}
    BATCH = None  # batch codes of the training rows of S, per modality (batch-correction terms)
    if args.batch_adv > 0 or args.batch_mmd > 0:
        args.batch_key = resolve_batch_key(args.target, args.batch_key, args.inputs_dir)
        attach_batch(data, args.target, args.batch_key, args.inputs_dir)
        BATCH = {m: pd.factorize(tr[m].obs['batch'].values, sort=True) for m in ['rna', 'atac']}
        BATCH = {m: (torch.as_tensor(c, dtype=torch.long, device=device), list(u)) for m, (c, u) in BATCH.items()}
        print('batch key', args.batch_key, {m: len(BATCH[m][1]) for m in BATCH}, flush=True)
    ## teachers: same nuclei, each in its own source-fitted feature view (rows aligned with the student's training rows)
    full = None if args.package_inputs else {m: ad.read_h5ad(raw_path(args.target, m, args.inputs_dir)) for m in ['rna', 'atac']}
    orig = {m: pd.Index([b.split('_', 1)[1] for b in tr[m].obs_names]) for m in ['rna', 'atac']}
    T, models = {}, {}
    for s in (teachers if args.package_inputs else []):  # package CLIP teachers (MLflow) on the package files aligned to their source
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'downstream'))
        from common import load_student
        src = tspec[s][0]
        model, tinfo = load_student(os.path.join(OUTPATH, args.package_inputs, args.target, src, '0', 'model_uri.txt'))
        gp = f"{tinfo['params']['n_genes']}_by_{tinfo['params']['n_peaks']}"
        model.to(device).eval()
        if args.teacher_dropout:
            model.train()
        for p in model.parameters():
            p.requires_grad_(False)
        models[s] = model
        T[s] = {m: pkg_rows(f'{m}_{gp}_aligned_source_{src}.h5ad', [orig[m]])[0][0] for m in ['rna', 'atac']}
        print(f'package teacher {s}: run {tinfo["run_id"]}, inputs {gp}', {m: T[s][m].shape for m in T[s]}, flush=True)
    for s in ([] if args.package_inputs else teachers):
        src, t_rep, t_dir = tspec[s]
        ck = torch.load(os.path.join(t_dir, args.target, src, str(t_rep), 'teacher.pt'), map_location='cpu', weights_only=False)
        tprep = EclarePrep.from_state(ck['prep'])
        model = CLIP(n_peaks=int(tprep.peak_keep.sum()), n_genes=int(tprep.hvg.sum()), **ck['params'])
        model.load_state_dict(ck['state_dict']); model.to(device).eval()
        if args.teacher_dropout:  # CLIP has no other train/eval-dependent layers
            model.train()
        for p in model.parameters():
            p.requires_grad_(False)
        models[s] = model
        T[s] = {'rna': tprep.rna(full['rna'][orig['rna'], pd.Index(ck['genes'])].X),
                'atac': tprep.atac(full['atac'][orig['atac'], pd.Index(ck['peaks'])].X)}
    del full
    ## raw counts no longer needed (memory): keep the evaluation barcodes only
    eval_barcodes = {m: ev[m].obs_names.copy() for m in ['rna', 'atac']}
    train_barcodes = {m: pd.Index([b.split('_', 1)[1] for b in tr[m].obs_names]) for m in ['rna', 'atac']}  # original barcodes, rows of S
    del data, tr, ev

## held-out 5% of training nuclei per modality for the alignment-loss scale (as run_ECLARE's validation pass)
idx = {m: rng.permutation(S[m].shape[0]) for m in ['rna', 'atac']}
n_val = {m: max(args.batch_size, int(0.05 * S[m].shape[0])) for m in ['rna', 'atac']}
val_idx = {m: idx[m][:n_val[m]] for m in idx}
train_idx = {m: idx[m][n_val[m]:] for m in idx}

T1 = float(np.log(np.expm1(1.)))  # softplus(T1) = 1: fixed temperatures, as --fixed_temperatures
Tp = float(np.log(np.expm1(args.temperature)))  # softplus(Tp) = --temperature (default 1 = T1)
student = CLIP(n_peaks=S['atac'].shape[1], n_genes=S['rna'].shape[1], num_units=args.num_units, num_layers=args.num_layers,
               dropout_p=args.dropout_p, decoder_loss=None, final_activation=args.final_activation).to(device)
kd = Knowledge_distillation_fn(device=device, paired=False, student_temperature=Tp, teacher_temperature=Tp, weights_temperature=T1,
                               weigh_distil_by_align_type='batch', learn_temperatures=args.learn_temperature, align_teacher_weighting='argmax')


class GradReverse(torch.autograd.Function):
    """identity forward; gradient x -w backward (DANN gradient-reversal layer)"""
    @staticmethod
    def forward(ctx, x, w):
        ctx.w = w
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.w * g, None


disc = None  # batch classifiers (one per modality) of the batch adversary
if BATCH is not None and args.batch_adv > 0:
    disc = torch.nn.ModuleDict({m: torch.nn.Sequential(torch.nn.Linear(args.num_units, 128), torch.nn.ReLU(), torch.nn.Linear(128, len(BATCH[m][1])))
                                for m in ['rna', 'atac']}).to(device)
optimizer = torch.optim.AdamW(list(student.parameters()) + list(kd.parameters()) + (list(disc.parameters()) if disc is not None else []),
                              lr=1e-3, weight_decay=0.01)
dense = lambda X, i: dense_rows(X, np.sort(i), device)
MASK = -1e4  # self-similarities excluded from the joint softmaxes (finite, so that masked KL terms are exactly 0)


def joint_logits(z_anchor, z_other_mod, scale):
    """anchor rows vs [other-modality nuclei | other nuclei of the anchor's own modality (self masked)]"""
    own = (z_anchor @ z_anchor.T) * scale
    own = own.masked_fill(torch.eye(len(z_anchor), dtype=torch.bool, device=own.device), MASK)
    return torch.cat([(z_anchor @ z_other_mod.T) * scale, own], 1)


def kl_rows(s_logits, t_logits):
    return F.kl_div(F.log_softmax(s_logits, 1), F.log_softmax(t_logits, 1).detach(), reduction='none', log_target=True).sum(1)


def scales():
    return (torch.exp(1 / kd.get_temperature_scaling(kd.student_temperature)), torch.exp(1 / kd.get_temperature_scaling(kd.teacher_temperature)))


def align_intra(zr, za):
    """OT-CLIP with within-modality negatives: targets from the best teacher's OT plan (argmax weighting, 'batch' values), as
    Knowledge_distillation_fn.ot_clip_loss_forward, but each anchor's softmax spans both modalities' batches"""
    t = int(torch.argmin(torch.stack(kd.all_teacher_ot_values)))
    plan = kd.all_teacher_ot_plans[t]  # (n_atac, n_rna)
    kd.all_teacher_ot_plans, kd.all_teacher_ot_values = [], []
    s_scale, _ = scales()
    loss = F.cross_entropy(joint_logits(za, zr, s_scale), plan.argmax(1))
    loss_T = F.cross_entropy(joint_logits(zr, za, s_scale), plan.T.argmax(1))
    return kd.align_loss_scale * 0.5 * (loss + loss_T)


def mmd_loss(zr, za):
    """unbiased multi-scale RBF MMD^2 between the (L2-normalized) RNA and ATAC batch embeddings; squared distances 2 - 2 cos"""
    def k(x, y):
        d = (2 - 2 * x @ y.T).clamp_min(0)
        return sum(torch.exp(-d / (2 * s * s)) for s in args.mmd_sigmas) / len(args.mmd_sigmas)
    krr, kaa = k(zr, zr), k(za, za)
    n, m = len(zr), len(za)
    return (krr.sum() - krr.diagonal().sum()) / (n * (n - 1)) + (kaa.sum() - kaa.diagonal().sum()) / (m * (m - 1)) - 2 * k(zr, za).mean()


def batch_losses(ir, ia):
    """eclare_pass for one pair of (unpaired) RNA and ATAC batches"""
    ir, ia = np.sort(ir), np.sort(ia)
    zr, _ = student(dense(S['rna'], ir), modality=0)
    za, _ = student(dense(S['atac'], ia), modality=1)
    distil, distil_T, align, align_T, off, off_T = [], [], [], [], [], []
    tC = []  # teachers' ATAC x RNA cosine matrices of the batch (teacher ensembles)
    for s in teachers:
        with torch.no_grad():
            tr_, _ = models[s](dense(T[s]['rna'], ir), modality=0)
            ta_, _ = models[s](dense(T[s]['atac'], ia), modality=1)
        tC.append(ta_ @ tr_.T)
        d, dT, a, aT, o, oT = kd(zr, za, tr_.detach(), ta_.detach(), 'teacher')
        if args.joint_kd:  # rows: ATAC anchors (d) and RNA anchors (dT), as kl_forward, over both modalities' nuclei
            s_scale, t_scale = scales()
            d = kl_rows(joint_logits(za, zr, s_scale), joint_logits(ta_, tr_, t_scale))
            dT = kl_rows(joint_logits(zr, za, s_scale), joint_logits(tr_, ta_, t_scale))
        distil.append(d); distil_T.append(dT); align.append(a); align_T.append(aT); off.append(o); off_T.append(oT)
    distil, distil_T, align, align_T, off, off_T = map(torch.stack, [distil, distil_T, align, align_T, off, off_T])
    mean_distil, w, w_T = kd.distil_loss_weighting(distil, distil_T, off - align, off_T - align_T)
    w_log = w.mean(1).detach().cpu().numpy()
    pick = int(torch.argmin(torch.stack(kd.all_teacher_ot_values)))  # teacher whose OT plan ECLARE's argmax weighting uses
    K = len(tC)
    if args.kd_ensemble == 'fused':  # log-linear pool: softmax(e * sum_t w_t C_t)
        s_scale, t_scale = scales()
        dl, dlT = kd.kl_forward(s_scale * (za @ zr.T), t_scale * sum(Wf[k] * tC[k] for k in range(K)))
        mean_distil = 0.5 * (dl.mean() + dlT.mean())
        w_log = Wf.cpu().numpy()
    elif W is not None:  # mixture with fixed weights
        mean_distil = sum(W[k] * 0.5 * (distil[k].mean() + distil_T[k].mean()) for k in range(K))
        w_log = W.cpu().numpy()
    if args.ot_ensemble == 'fused':  # one OT plan on the consensus of the batch-standardised teacher similarities
        s_scale, _ = scales()
        if args.fuse_raw:
            Cz = sum(Wf[k] * tC[k] for k in range(K))
        else:
            Cz = sum(Wf[k] * (tC[k] - tC[k].mean()) / tC[k].std().clamp_min(1e-8) for k in range(K))
        plan = ot_solve(Cz.max() - Cz).plan  # (n_atac, n_rna), uniform marginals
        logits = s_scale * (za @ zr.T)
        align_student = kd.align_loss_scale * 0.5 * (F.cross_entropy(logits, plan.argmax(1)) + F.cross_entropy(logits.T, plan.T.argmax(1)))
        kd.all_teacher_ot_plans, kd.all_teacher_ot_values = [], []
    elif args.ot_ensemble == 'fixed':  # OT plan of one teacher
        ot_w = torch.zeros(K, device=zr.device); ot_w[teachers.index(args.ot_teacher)] = 1.0
        _, _, align_student, _, _, _ = kd(zr, za, tr_.detach(), ta_.detach(), 'student', ot_clip_loss_weights=ot_w)
    elif args.intra_negatives:
        align_student = align_intra(zr, za)
    else:
        ot_w = None
        if args.ot_ensemble == 'softmax':  # average OT plan: softmax(1 - cost) weights, or the fixed weights
            kd.align_teacher_weighting = 'softmax'
            ot_w = W
        _, _, align_student, _, _, _ = kd(zr, za, tr_.detach(), ta_.detach(), 'student', ot_clip_loss_weights=ot_w)
    if args.mmd_weight > 0 and args.mmd_clean:  # overlap of the dropout-free (inference) embeddings of the same batches, with gradients
        was_training = student.training
        student.eval()
        zr_c, _ = student(dense(S['rna'], ir), modality=0)
        za_c, _ = student(dense(S['atac'], ia), modality=1)
        student.train(was_training)
        mmd = mmd_loss(zr_c, za_c)
    elif args.mmd_weight > 0:
        mmd = mmd_loss(zr, za)
    else:
        mmd = torch.zeros((), device=zr.device)
    ## batch terms on the dropout-free (inference) embeddings when the clean pass is on, as the modality MMD (train-mode dropout noise
    ## already blurs batches, so a term on the noisy embeddings would see ~0); otherwise on the training embeddings (no-dropout regime: same)
    bterms = batch_terms(zr_c, za_c, ir, ia) if (args.mmd_weight > 0 and args.mmd_clean) else batch_terms(zr, za, ir, ia)
    return mean_distil, align_student, w_log, mmd, pick, bterms


def batch_terms(zr, za, ir, ia):
    """batch effects batch-correction terms of one pair of minibatches (rows ir / ia of S, sorted as in batch_losses):
      adv   mean over modalities of the batch classifier's cross-entropy through the gradient-reversal layer (adds w x reversed gradient
            to the encoder); acc = its accuracy (monitoring)
      bmmd  mean over modalities of the size-weighted mean, over batch labels with >= 8 nuclei, of MMD^2(label's nuclei, other nuclei)"""
    zero = torch.zeros((), device=zr.device)
    out = {'adv': zero, 'adv_acc': float('nan'), 'bmmd': zero}
    if BATCH is None:
        return out
    ys = {'rna': BATCH['rna'][0][torch.as_tensor(ir, device=zr.device)], 'atac': BATCH['atac'][0][torch.as_tensor(ia, device=zr.device)]}
    zs = {'rna': zr, 'atac': za}
    if disc is not None:
        ce, acc = [], []
        for m in ['rna', 'atac']:
            logits = disc[m](GradReverse.apply(zs[m], args.batch_adv))
            ce.append(F.cross_entropy(logits, ys[m])); acc.append(float((logits.argmax(1) == ys[m]).float().mean()))
        out['adv'], out['adv_acc'] = 0.5 * (ce[0] + ce[1]), float(np.mean(acc))
    if args.batch_mmd > 0:
        tot = []
        for m in ['rna', 'atac']:
            y, z = ys[m], zs[m]
            num, den = zero, 0
            for b in torch.unique(y):
                sel = y == b
                nb_ = int(sel.sum())
                if nb_ < 8 or len(y) - nb_ < 8:
                    continue
                num = num + nb_ * mmd_loss(z[sel], z[~sel]); den += nb_
            tot.append(num / den if den else zero)
        out['bmmd'] = 0.5 * (tot[0] + tot[1])
    return out


def batches(index, rng_):
    r, a = rng_.permutation(index['rna']), rng_.permutation(index['atac'])
    n = min(len(r), len(a)) // args.batch_size
    for b in range(n):
        yield r[b * args.batch_size:(b + 1) * args.batch_size], a[b * args.batch_size:(b + 1) * args.batch_size]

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


@torch.no_grad()
def geometry():
    """dropout-off geometry of the evaluation nuclei (monitoring only; consumes no random numbers): mix30 = fraction of the 30 nearest
    neighbours (cosine, RNA + ATAC) from the other modality; nbr30 = median cosine to the 30th same-modality neighbour; paired targets:
    matched = median cosine of true pairs, foscttm = 1-FOSCTTM"""
    r = F.normalize(torch.from_numpy(embed(S_eval['rna'], 0)).to(device), dim=1)
    a = F.normalize(torch.from_numpy(embed(S_eval['atac'], 1)).to(device), dim=1)
    X = torch.cat([r, a]); mod = torch.cat([torch.zeros(len(r)), torch.ones(len(a))]).to(device)
    Sx = X @ X.T; Sx.fill_diagonal_(-2.)
    out = {'mix30': float((mod[Sx.topk(30, dim=1).indices] != mod[:, None]).float().mean())}
    Srr = r @ r.T; Srr.fill_diagonal_(-2.); Saa = a @ a.T; Saa.fill_diagonal_(-2.)
    out['nbr30_rna'] = float(Srr.topk(30, dim=1).values[:, 29].median()); out['nbr30_atac'] = float(Saa.topk(30, dim=1).values[:, 29].median())
    if args.target not in UNPAIRED_TARGETS:
        C = r @ a.T; d = C.diag()
        out['matched'] = float(d.median())
        out['foscttm'] = float(1 - 0.5 * ((C > d[:, None]).float().mean() + (C > d[None, :]).float().mean()))
    del Sx, Srr, Saa
    return out


with rec.phase('train'):
    ## alignment-loss scale from the held-out training nuclei, before training (run_ECLARE)
    with torch.no_grad():
        d_sum, a_sum, nb = 0.0, 0.0, 0
        for ir, ia in batches(val_idx, np.random.default_rng(seed)):
            dl, al, *_ = batch_losses(ir, ia); d_sum += dl.item(); a_sum += al.item(); nb += 1
    kd.align_loss_scale = (d_sum / nb) / (a_sum / nb)
    print(f'align_loss_scale = {kd.align_loss_scale:.4f}', flush=True)
    log = [{'epoch': -1, **geometry()}] if args.monitor else []
    for epoch in range(args.epochs):
        student.train()
        tot, dsum, asum, msum, wsum, nb = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        bsum = {'adv': 0.0, 'adv_acc': 0.0, 'bmmd': 0.0}
        picks = np.zeros(len(teachers))
        for ir, ia in batches(train_idx, rng):
            dl, al, w, mm, pk, bt = batch_losses(ir, ia)
            picks[pk] += 1
            loss = args.distil_lambda * dl + (1 - args.distil_lambda) * al
            if args.mmd_weight > 0:
                loss = loss + args.mmd_weight * mm
            if disc is not None:  # weight inside the gradient-reversal layer (classifier trained at full strength)
                loss = loss + bt['adv']
            if args.batch_mmd > 0:
                loss = loss + args.batch_mmd * bt['bmmd']
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            tot += loss.item(); dsum += dl.item(); asum += al.item(); msum += mm.item(); wsum = wsum + w; nb += 1
            for k_ in bsum:
                bsum[k_] += float(bt[k_]) if k_ == 'adv_acc' else bt[k_].item()
        log.append({'epoch': epoch, 'loss': tot / nb, 'distil': dsum / nb, 'align': asum / nb, 'mmd': msum / nb,
                    **({f'batch_{k_}': v / nb for k_, v in bsum.items()} if BATCH is not None else {}),
                    **{f'w_{s}': float(x) for s, x in zip(teachers, wsum / nb)},
                    **{f'pick_{s}': float(x) for s, x in zip(teachers, picks / nb)},
                    'T_student': float(kd.get_temperature_scaling(kd.student_temperature)), **(geometry() if args.monitor else {})})
        if args.val_every and (epoch + 1) % args.val_every == 0:  # validation loss (does not touch the training random streams: eval mode, own batch order)
            student.eval(); vd, va, vm, vn = 0.0, 0.0, 0.0, 0
            with torch.no_grad():
                for ir, ia in batches(val_idx, np.random.default_rng(seed)):
                    dl, al, _, mm, _, _ = batch_losses(ir, ia); vd += dl.item(); va += al.item(); vm += mm.item(); vn += 1
            vd, va, vm = vd / vn, va / vn, vm / vn
            log[-1].update({'val_loss': args.distil_lambda * vd + (1 - args.distil_lambda) * va + (args.mmd_weight * vm if args.mmd_weight > 0 else 0.0),
                            'val_distil': vd, 'val_align': va, 'val_mmd': vm})
            student.train()
        if (epoch + 1) in args.save_epochs:
            save_latents(args.outdir, f'target_eval_ep{epoch + 1}', embed(S_eval['rna'], 0), embed(S_eval['atac'], 1), eval_barcodes['rna'],
                         atac_barcodes=eval_barcodes['atac'] if args.target in UNPAIRED_TARGETS else None)
        print(log[-1], flush=True)
    pd.DataFrame(log).to_csv(os.path.join(args.outdir, 'training_log.csv'), index=False)

with rec.phase('embed'):
    rna_bc, atac_bc = eval_barcodes['rna'], eval_barcodes['atac']
    atac_bc = None if args.target not in UNPAIRED_TARGETS else atac_bc
    save_latents(args.outdir, 'target_eval', embed(S_eval['rna'], 0, args.inference_dropout), embed(S_eval['atac'], 1, args.inference_dropout), rna_bc, atac_barcodes=atac_bc)
    if args.inference_dropout:  # dropout-free latents kept for comparison (not scored by the driver)
        save_latents(args.outdir, 'target_eval_nodropout', embed(S_eval['rna'], 0), embed(S_eval['atac'], 1), rna_bc, atac_barcodes=atac_bc)
    elif args.save_dropout_latents:  # dropout-on latents of the same model, for comparison
        save_latents(args.outdir, 'target_eval_dropout', embed(S_eval['rna'], 0, True), embed(S_eval['atac'], 1, True), rna_bc, atac_barcodes=atac_bc)
    if args.save_all_latents:  # every target nucleus; RNA and ATAC rows listed separately (training rows are shuffled per modality)
        all_bc = {m: list(train_barcodes[m]) + list(eval_barcodes[m]) for m in ['rna', 'atac']}
        modes = [('target_all', args.inference_dropout)] + ([('target_all_nodropout', False)] if args.inference_dropout else [('target_all_dropout', True)])
        for part, drop in modes:
            save_latents(args.outdir, part, np.vstack([embed(S['rna'], 0, drop), embed(S_eval['rna'], 0, drop)]),
                         np.vstack([embed(S['atac'], 1, drop), embed(S_eval['atac'], 1, drop)]), all_bc['rna'], atac_barcodes=all_bc['atac'])

if args.save_model:  # everything needed to embed any target nucleus from its raw counts (downstream/harness_student.py)
    torch.save({'state_dict': {k: v.cpu() for k, v in student.state_dict().items()},
                'params': {'num_units': args.num_units, 'num_layers': args.num_layers, 'dropout_p': args.dropout_p,
                           'final_activation': args.final_activation, 'decoder_loss': None},
                'n_genes': int(S['rna'].shape[1]), 'n_peaks': int(S['atac'].shape[1]),
                'prep': None if prep is None else prep.state(), 'genes': student_features['genes'], 'peaks': student_features['peaks'],
                'package_inputs': None if not args.package_inputs else {'teacher_job': args.package_inputs, 'student_features': args.package_student_features},
                'target': args.target, 'rep': args.rep, 'seed': seed, 'teachers': {t: list(map(str, tspec[t])) for t in teachers},
                'teacher_weights': None if W is None else {t: float(x) for t, x in zip(teachers, W.cpu())},
                'settings': vars(args)}, os.path.join(args.outdir, 'student.pt'))

write_json(os.path.join(args.outdir, 'info.json'), {
    'method': 'KD-CLIP' if args.source else 'ECLARE', 'teachers': teachers, 'teacher_dir': args.teacher_dir, 'mode': 'inductive',
    'embedding': 'dropout active at inference (p=%.2f, seeded), as the published validation' % args.dropout_p if args.inference_dropout else 'inference mode (dropout off)',
    'settings': vars(args), 'n_genes': int(S['rna'].shape[1]), 'n_peaks': int(S['atac'].shape[1]),
    'n_train': {m: int(len(train_idx[m])) for m in train_idx}, 'align_loss_scale': float(kd.align_loss_scale)})
rec.write()
print('done', flush=True)
