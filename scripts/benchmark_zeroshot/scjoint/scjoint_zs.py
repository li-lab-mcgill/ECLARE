"""
Zero-shot benchmark runner: scJoint stage 1 (Lin et al., Nat Biotechnol 2022), scjoint_env.
Uses the model and losses of the scJoint code fetched by third_party/install_third_party.sh (upstream + patch) (Net_encoder, Net_cell, CellLoss,
EncodingLoss, L1regularization) and its stage-1 training loop and default settings for 10x data (batch 256, SGD lr 0.01 / momentum 0.9,
lr decay every 20 epochs, 20 epochs, p = 0.8, 64-dim embedding, seed 1), with binarized inputs as in scJoint.
Trained on source training nuclei: labelled RNA (source cell types) and unlabelled ATAC gene activity (GRCh38 gene body + 2 kb upstream).
Target RNA and ATAC (gene activity) nuclei are embedded separately with the trained encoder (L2-normalized, as written by scJoint).
Target embeddings are written in the order of the target nuclei, with barcodes checked against the cell-type labels.
"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
SCJOINT_DIR = os.path.join(os.environ.get('ECLARE_THIRD_PARTY', os.path.join(os.path.dirname(HERE), 'third_party', 'src')), 'scJoint')  # third_party/install_third_party.sh
sys.path.insert(0, SCJOINT_DIR)
from io_utils import common_argparser, load_pair, save_latents, write_json, RunRecorder, gene_coords, gene_peak_mask, gene_activity

import numpy as np
import torch
from util.model_regress import Net_encoder, Net_cell
from util.closs import L1regularization, CellLoss, EncodingLoss

parser = common_argparser('scJoint zero-shot runner')
parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--epochs', type=int, default=20)
parser.add_argument('--lr', type=float, default=0.01)
parser.add_argument('--lr_decay_epoch', type=int, default=20)
parser.add_argument('--momentum', type=float, default=0.9)
parser.add_argument('--p', type=float, default=0.8)
parser.add_argument('--seed', type=int, default=1)
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
rec = RunRecorder(args.outdir)
torch.manual_seed(args.seed); np.random.seed(args.seed)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
assert device == 'cuda', 'scJoint losses require CUDA (closs._one_hot / EncodingLoss use cuda tensors)'

with rec.phase('load'):
    data = load_pair(args.source, args.target, args.rep, args.inputs_dir)
    coords = gene_coords(args.inputs_dir)
    genes = data['source_train']['rna'].var_names
    genes = genes[genes.isin(coords.index)]
    mask = gene_peak_mask(genes, data['source_train']['atac'].var_names, args.inputs_dir)

def binarized(part):
    rna = data[part]['rna'][:, genes].X
    ga = gene_activity(data[part]['atac'].X, mask)
    return (rna > 0).astype(np.float32).tocsr(), (ga > 0).astype(np.float32).tocsr()

with rec.phase('train'):
    rna_tr, atac_tr = binarized('source_train')
    labels_str = data['source_train']['rna'].obs['cell_type'].values
    classes, labels = np.unique(labels_str, return_inverse=True)
    encoder = torch.nn.DataParallel(Net_encoder(len(genes)).to(device))
    cell = torch.nn.DataParallel(Net_cell(len(classes)).to(device))
    criterion_cell, criterion_encoding, l1 = CellLoss(), EncodingLoss(dim=64, p=args.p, use_gpu=True), L1regularization()
    opt_enc = torch.optim.SGD(encoder.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=0)
    opt_cell = torch.optim.SGD(cell.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=0)
    rng = np.random.default_rng(args.seed)
    iters_per_epoch = int(np.ceil(atac_tr.shape[0] / args.batch_size))  # as scJoint: one epoch = number of ATAC batches
    for epoch in range(args.epochs):
        lr = args.lr * (0.1 ** (epoch // args.lr_decay_epoch))
        for opt in (opt_enc, opt_cell):
            for g in opt.param_groups:
                g['lr'] = lr
        encoder.train(); cell.train()
        for _ in range(iters_per_epoch):
            ri = rng.integers(0, rna_tr.shape[0], args.batch_size)  # scJoint samples nuclei with replacement
            ai = rng.integers(0, atac_tr.shape[0], args.batch_size)
            rna_x = torch.from_numpy(rna_tr[ri].toarray()).to(device)
            atac_x = torch.from_numpy(atac_tr[ai].toarray()).to(device)
            rna_y = torch.from_numpy(labels[ri]).long().to(device)
            rna_emb, atac_emb = encoder(rna_x), encoder(atac_x)
            cell_loss = criterion_cell(cell(rna_emb), rna_y)
            encoding_loss = criterion_encoding([atac_emb], [rna_emb])
            ## same update order as scJoint's TrainingProcessStage1.train
            opt_enc.zero_grad()
            l1(encoder).backward(retain_graph=True)
            encoding_loss.backward(retain_graph=True)
            opt_cell.zero_grad()
            cell_loss.backward(retain_graph=True)
            l1(cell).backward(retain_graph=True)
            opt_enc.step(); opt_cell.step()
        print(f'epoch {epoch}: encoding loss {encoding_loss.item():.3f}, cell loss {cell_loss.item():.3f}', flush=True)

@torch.no_grad()
def embed(X):
    encoder.eval()
    out = []
    for i in range(0, X.shape[0], 2048):
        e = encoder(torch.from_numpy(X[i:i + 2048].toarray()).to(device)).cpu().numpy()
        out.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    return np.vstack(out)

with rec.phase('embed'):
    for part in ['target_eval', 'source_heldout']:
        rna_x, atac_x = binarized(part)
        save_latents(args.outdir, part, embed(rna_x), embed(atac_x), data[part]['rna'].obs_names)

write_json(os.path.join(args.outdir, 'info.json'), {
    'method': 'scJoint (stage 1)', 'code': SCJOINT_DIR, 'settings': vars(args), 'n_genes': int(len(genes)), 'n_classes': int(len(classes)),
    'atac_input': 'binarized gene activity (peaks within gene body + 2 kb upstream, gencode v38)', 'n_source_train': int(rna_tr.shape[0])})
rec.write(n_source_train=int(rna_tr.shape[0]))
print('done', flush=True)
