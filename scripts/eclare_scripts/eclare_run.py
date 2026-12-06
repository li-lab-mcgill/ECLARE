#%%
import os
from copy import deepcopy
from argparse import ArgumentParser
import torch
import numpy as np
from glob import glob
import optuna
import socket
import pickle
import json

import mlflow
from mlflow import get_artifact_uri, MlflowClient
from mlflow.pytorch import log_model
from mlflow.models.signature import ModelSignature
from mlflow.types import Schema, TensorSpec

from eclare.setup_utils import return_setup_func_from_dataset, teachers_setup
from eclare.models import get_clip_hparams
from eclare.run_utils import get_or_create_experiment, run_ECLARE
from eclare.tune_utils import tune_ECLARE
from eclare.post_hoc_utils import plot_umap_embeddings, create_celltype_palette, get_latents
from eclare.data_utils import fetch_data_from_loader_light


if __name__ == "__main__":

    parser = ArgumentParser(description='')
    parser.add_argument('--outdir', type=str, default=os.environ.get('OUTPATH', ''),
                        help='output directory')
    parser.add_argument('--clip_job_id', type=str, default=None,
                        help='Job ID of CLIP training')
    parser.add_argument('--experiment_job_id', type=str, default=None,
                        help='Job ID of experiment')
    parser.add_argument('--ordinal_job_id', type=str, default=None,
                        help='Job ID of ORDINAL training')
    parser.add_argument('--eclare_job_id', type=str, default=None,
                        help='Job ID of ECLARE student training')
    parser.add_argument('--total_epochs', type=int, default=2,
                        help='number of epochs')
    parser.add_argument('--batch_size', type=int, default=800,
                        help='batch size')
    parser.add_argument('--loss_type', type=str, default='knowledge_distillation',
                        help='type of loss to use for training')
    parser.add_argument('--loop_order', type=str, default='batches_first',
                        help='order of loops in training')
    parser.add_argument('--save_latents', action='store_true',
                        help='save latents during training')
    parser.add_argument('--genes_by_peaks_str', type=str, default='10112_by_56354', ## aligned with MDD data
                        help='genes by peaks string')
    parser.add_argument('--source_dataset_embedder', action='store_true', default=False,
                        help='use a dataset embedder')
    parser.add_argument('--valid_subsample', type=int, default=2000,
                        help='number of nuclei to subsample for validation')
    parser.add_argument('--source_dataset', type=str, default=None,
                        help='source dataset')
    parser.add_argument('--target_dataset', type=str, default=None,
                        help='target dataset')
    parser.add_argument('--replicate_idx', type=int, default=0,
                        help='replicate index')
    parser.add_argument('--feature', type=str, default=None,
                        help='feature to run')
    parser.add_argument('--tune_hyperparameters', action='store_true', default=False,
                        help='tune hyperparameters')
    parser.add_argument('--n_trials', type=int, default=10, metavar='N',
                        help='number of trials for hyperparameter tuning')
    parser.add_argument('--metric_to_optimize', type=str, default='compound_metric', metavar='M',
                        help='metric to optimize during hyperparameter tuning')
    parser.add_argument('--ignore_sources', nargs='+', type=str, default=[None],
                        help='List of sources to ignore')
    parser.add_argument('--dropout_p', type=float, default=None,
                        help='override default dropout probability of student (0 for no dropout)')
    parser.add_argument('--final_dropout_position', type=str, default=None, choices=['after_relu', 'before_relu'],
                        help='override position of dropout in final student encoder layer, relative to its ReLU')
    parser.add_argument('--final_activation', type=str, default=None, choices=['relu', 'none'],
                        help="activation of the final student encoder layer: 'relu' (default, as published) or 'none' (linear output before L2)")
    parser.add_argument('--num_units', type=int, default=None,
                        help='override default number of units of student encoders (e.g. 256 for MDD integration, as in 2025 runs)')
    parser.add_argument('--num_layers', type=int, default=None,
                        help='override default number of layers of student encoders (e.g. 2 for MDD integration, as in 2025 runs)')
    parser.add_argument('--hparams_json', type=str, default=None,
                        help='json file of student hyperparameters, applied on top of defaults and overrides (e.g. best hyperparameters of a previous tuning study)')
    parser.add_argument('--fixed_temperatures', action='store_true', default=False,
                        help='fix student, teacher and teacher-weight temperatures at 1 rather than learning them (as in 2025 MDD runs)')
    parser.add_argument('--distil_lambda', type=float, default=None,
                        help='override default weight of distillation loss vs alignment loss (e.g. 0.1, as in 2025 MDD runs)')
    parser.add_argument('--student_full_features', action='store_true', default=False,
                        help='for KD-CLIP on unaligned targets (e.g. MDD), train student on full target features (genes_by_peaks_str of unaligned target data) rather than features aligned with the teacher')
    parser.add_argument('--eval_every', type=int, default=1,
                        help='evaluate on validation data every N epochs (and at the last epoch)')
    parser.add_argument('--legacy_train_mode_validation', action='store_true', default=False,
                        help='validate in train mode (dropout on) and return a train-mode student, as the original code did '
                             '(sets the alignment-loss scale from dropout-noised embeddings); pass it to reproduce the Fig. 4 / Fig. 5 package students')
    parser.add_argument('--en_lineage_only', action='store_true', default=False,
                        help='keep only excitatory-neuron-lineage nuclei of PFC_Zhu / PFC_V1_Wang (applied unconditionally by the code of '
                             '2025-10-06 to the release; pass it to reproduce models trained in that window, e.g. the Fig. 5 teacher and student)')
    parser.add_argument('--mdd_exn_only', action='store_true', default=False,
                        help='keep only ExN nuclei from MDD data')
    parser.add_argument('--mdd_aux_source', type=str, default=None,
                        help='MDD KD-CLIP with an aligned source (e.g. PFC_Zhu): also train on nuclei of this dataset (its files aligned to the '
                             'MDD features), appended as unpaired RNA and ATAC nuclei to the student and teacher loaders. Unset: MDD nuclei only '
                             '(default, as in 2025 runs)')
    parser.add_argument('--mdd_aux_reps', type=str, default=None,
                        help='with --mdd_aux_source: replication count per cell type of the auxiliary nuclei, e.g. '
                             '"RG:4,IPC:4,EN-fetal-early:2,EN-fetal-late:1" (cell types not listed are left out; > 1 = upsampling by duplication)')
    parser.add_argument('--mdd_upsample_csv', type=str, default=None,
                        help='MDD with aligned features: csv (barcode, modality, reps) of MDD nuclei to duplicate in the student and teacher '
                             'training data (e.g. the lowest ordinal-pseudotime decile x4; scripts/downstream/mdd_ordinal_scores.py). Unset: none')
    parser.add_argument('--mdd_aux_pure_stride', type=int, default=None,
                        help='with --mdd_aux_source: dataset-pure batches, one batch of auxiliary nuclei after every N batches of MDD nuclei '
                             '(same pattern for RNA and ATAC, so OT pseudo-pairs stay within a dataset). Unset: batches mix both datasets')
    parser.add_argument('--mmd_weight', type=float, default=None,
                        help='weight of an optional modality-overlap term of the student loss: multi-scale RBF MMD between the student RNA and ATAC embeddings of a batch (unset or 0: no such term, as in 2025 runs)')
    parser.add_argument('--mmd_sigmas', nargs='+', type=float, default=None,
                        help='kernel widths of the MMD term (default: 0.02 0.05 0.1 0.2 0.35)')
    parser.add_argument('--mmd_clean', action='store_true', default=False,
                        help='compute the MMD term on a second, dropout-free forward pass of the student (only matters if dropout_p > 0)')
    parser.add_argument('--batch_mmd', type=float, default=None,
                        help='weight of an optional within-modality batch-correction term of the student loss: multi-scale RBF MMD between the '
                             'embeddings of each batch label\'s nuclei and the other nuclei of the minibatch, per modality (kernel widths of '
                             '--mmd_sigmas; on the dropout-free pass with --mmd_clean). Unset or 0: no such term (default, as in 2025 runs)')
    parser.add_argument('--batch_mmd_keys', nargs='+', type=str, default=None,
                        help='obs column(s) of the target nuclei holding the batch label for --batch_mmd: one key for both modalities, or the '
                             'RNA key then the ATAC key (default: batch, i.e. the dataset\'s batch group used by the loaders, the donor). Prefer '
                             'technical labels (library, chemistry, sequencing batch) where available: donor labels also carry biology')
    parser.add_argument('--align_teacher_weighting', type=str, default=None, choices=['argmax', 'softmax', 'consensus'],
                        help='OT-CLIP target of the student: OT plan of the most confident teacher per batch (argmax, default), softmax-weighted '
                             'teachers\' plans, or one OT plan on the average of the teachers\' cosine similarities (consensus)')
    parser.add_argument('--teacher_weights_json', type=str, default=None,
                        help='json {teacher: weight}: fixed teacher weights for the KD mixture and the consensus OT target (e.g. LOSO weights '
                             'fitted on held-out paired datasets, scripts/downstream/loso_teacher_weights.py); unset: as published')
    parser.add_argument('--seed', type=int, default=None,
                        help='random seed for torch and numpy (unset: unseeded, as in 2025 runs)')
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
    #args = parser.parse_known_args()[0]

    if torch.cuda.is_available():
        print('CUDA available')
        num_gpus = torch.cuda.device_count()
        device   = torch.device(f'cuda:{num_gpus-1}')
        torch.cuda.set_device(device.index)  # default device used by e.g. AnnLoader
    else:
        print('CUDA not available, set default to CPU')
        device   = 'cpu'

    ## Check number of cpus (does not work in interactive SALLOC environment)
    cpus_per_task = os.environ.get('SLURM_CPUS_PER_TASK')
    if cpus_per_task:
        cpus_per_task = int(cpus_per_task)
    else:
        cpus_per_task = 1  # Default to 1 if not set

    print(f"Allocated CPUs: {cpus_per_task}")

    ## extract data
    outpath = os.environ.get('OUTPATH', args.outdir)

    print('Extracting data')

    target_dataset_og = args.target_dataset
    replicate_idx = str(args.replicate_idx)    

    ## get eclare student model, if eclare_job_id is provided
    if args.eclare_job_id is not None:
        eclare_student_model_uri_paths_str = f'eclare_*{args.eclare_job_id}/{target_dataset_og}/{replicate_idx}/model_uri.txt'
        eclare_student_model_uri_paths = glob(os.path.join(outpath, eclare_student_model_uri_paths_str))
        assert len(eclare_student_model_uri_paths) > 0, f'Model URI path not found @ {eclare_student_model_uri_paths_str}'
        with open(eclare_student_model_uri_paths[0], 'r') as f:
            model_uris = f.read().strip().splitlines()
            model_uri = model_uris[0]
            eclare_student_model = mlflow.pytorch.load_model(model_uri, device=device)
        eclare_student_model.train()
    else:
        eclare_student_model = None # will get instantiated in run_ECLARE

    ## get teacher model uri paths based on experiment type

    # kd-clip
    if (args.source_dataset is not None) and (args.target_dataset != 'MDD'):
        model_uri_paths_str = f'clip_*{args.clip_job_id}/{args.target_dataset}/{args.source_dataset}/{replicate_idx}/model_uri.txt'

    # eclare
    elif (args.source_dataset is None) and (args.target_dataset not in ['MDD', 'Cortex_Velmeshev']):
        model_uri_paths_str = f'clip_*{args.clip_job_id}/{target_dataset_og}/**/{replicate_idx}/model_uri.txt'

    # kd-clip mdd or cortex_velmeshev
    elif (args.source_dataset is not None) and (args.target_dataset in ['MDD', 'Cortex_Velmeshev']):
        model_uri_paths_str = f'clip_{args.target_dataset.lower()}_*{args.clip_job_id}/{args.target_dataset}/{args.source_dataset}/{replicate_idx}/model_uri.txt'

    # eclare mdd or cortex_velmeshev
    elif (args.source_dataset is None) and (args.target_dataset in ['MDD', 'Cortex_Velmeshev']):
        model_uri_paths_str = f'clip_{args.target_dataset.lower()}_*{args.clip_job_id}/{target_dataset_og}/**/{replicate_idx}/model_uri.txt'

    model_uri_paths = glob(os.path.join(outpath, model_uri_paths_str))
    assert len(model_uri_paths) > 0, f'Model URI path not found @ {model_uri_paths_str}'

    # ordinal model
    if args.ordinal_job_id is not None:
        ordinal_model_uri_paths_str = f'ordinal_*{args.ordinal_job_id}/model_uri.txt'
        ordinal_model_uri_paths = glob(os.path.join(outpath, ordinal_model_uri_paths_str))
        assert len(ordinal_model_uri_paths) > 0, f'Model URI path not found @ {ordinal_model_uri_paths_str}'

        ## Load the model
        with open(ordinal_model_uri_paths[0], 'r') as f:
            model_uris = f.read().strip().splitlines()
            model_uri = model_uris[0]
        ordinal_model = mlflow.pytorch.load_model(model_uri, device=device)

    else:
        ordinal_model = None

    ##Get student loaders
    args_tmp = deepcopy(args)

    datasets_with_unaligned = ['DLPFC_Anderson', 'DLPFC_Ma', 'PFC_Zhu', 'PFC_V1_Wang', 'Cortex_Velmeshev', 'MDD']
    if (target_dataset_og in datasets_with_unaligned) and ((len(model_uri_paths) > 1) or args.student_full_features or (args.source_dataset is None)):
        args_tmp.source_dataset = args.target_dataset
        args_tmp.target_dataset = None  # could be any dataset, specified to skip processing (or do further zero-shot tasks)
    elif (target_dataset_og in datasets_with_unaligned) and (len(model_uri_paths) == 1):
        print("Use aligned dataset for target")
    else:
        args_tmp.source_dataset = args.target_dataset
        args_tmp.target_dataset = 'MDD'

    student_setup_func = return_setup_func_from_dataset(args.target_dataset)
    
    if args.ordinal_job_id is None:
        student_rna_train_loader, student_atac_train_loader, student_atac_train_num_batches, student_atac_train_n_batches_str_length, student_atac_train_total_epochs_str_length, student_rna_valid_loader, student_atac_valid_loader, student_atac_valid_num_batches, student_atac_valid_n_batches_str_length, student_atac_valid_total_epochs_str_length, n_peaks, n_genes, atac_valid_idx, rna_valid_idx, genes_to_peaks_binary_mask =\
                student_setup_func(args_tmp, return_type='loaders')
    else:
        student_rna_train_loader, student_atac_train_loader, student_atac_train_num_batches, student_atac_train_n_batches_str_length, student_atac_train_total_epochs_str_length, student_rna_valid_loader, student_atac_valid_loader, student_atac_valid_num_batches, student_atac_valid_n_batches_str_length, student_atac_valid_total_epochs_str_length, n_peaks, n_genes, atac_valid_idx, rna_valid_idx, genes_to_peaks_binary_mask =\
            student_setup_func(args_tmp, return_type='loaders', keep_group=[''])
    
    ## Setup teachers
    datasets, models, teacher_rna_train_loaders, teacher_atac_train_loaders, teacher_rna_valid_loaders, teacher_atac_valid_loaders = \
        teachers_setup(model_uri_paths, args, device)
    
    ## Extract validation cell IDs
    valid_cell_ids_rna = student_rna_valid_loader.dataset.obs_names.tolist()
    valid_cell_ids_atac = student_atac_valid_loader.dataset.obs_names.tolist()

    ## Confirm that validation cell IDs are the same for all teachers and student
    for dataset in datasets:
        valid_cell_ids_rna_ = teacher_rna_valid_loaders[dataset].dataset.obs_names.tolist()
        valid_cell_ids_atac_ = teacher_atac_valid_loaders[dataset].dataset.obs_names.tolist()
        assert set(valid_cell_ids_rna) == set(valid_cell_ids_rna_), f'Validation RNA cell IDs do not match in {dataset}'
        assert set(valid_cell_ids_atac) == set(valid_cell_ids_atac_), f'Validation ATAC cell IDs do not match in {dataset}'

    run_args = {
        'args': args,
        'student_rna_train_loader': student_rna_train_loader,
        'student_rna_valid_loader': student_rna_valid_loader,
        'student_atac_train_loader': student_atac_train_loader,
        'student_atac_valid_loader': student_atac_valid_loader,
        'teacher_rna_train_loaders': teacher_rna_train_loaders,
        'teacher_atac_train_loaders': teacher_atac_train_loaders,
        'teacher_rna_valid_loaders': teacher_rna_valid_loaders,
        'teacher_atac_valid_loaders': teacher_atac_valid_loaders,
        'teacher_models': models,
    }

    ## get or create mlflow experiment
    if args.target_dataset in ['MDD', 'Cortex_Velmeshev']:
        experiment = get_or_create_experiment(f'clip_{args.target_dataset.lower()}_{args.clip_job_id}')
    else:
        experiment = get_or_create_experiment(f'clip_{args.clip_job_id}')

    experiment_name = experiment.name
    experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_name)

    client = MlflowClient()

    # 1. Get or create experiment type run
    experiment_type = 'ECLARE' if args.source_dataset is None else 'KD_CLIP'
    exp_type_run_name = f'{experiment_type}_{args.experiment_job_id}'
    exp_type_filter = f"tags.mlflow.runName = '{exp_type_run_name}'"
    exp_type_runs = client.search_runs(experiment_ids=[experiment_id], filter_string=exp_type_filter)
    
    if not exp_type_runs:
        print(f"Creating new experiment type run: {exp_type_run_name}")
        exp_type_run = client.create_run(experiment_id, run_name=exp_type_run_name)
        client.set_tag(exp_type_run.info.run_id, "experiment_type", experiment_type)
    else:
        print(f"Reusing existing experiment type run: {exp_type_run_name}")
        exp_type_run = exp_type_runs[0]  # Take the first (is the most recent?)

    # 2. Get or create data run with more specific filtering
    if args.source_dataset is not None:
        data_run_and_replicate_name = f'{args.source_dataset}-to-{args.target_dataset}-{args.replicate_idx}'
    elif (args.source_dataset is None) and (args.ignore_sources != [None]):
        data_run_and_replicate_name = f'{args.target_dataset}-IGNORE-{"_".join(args.ignore_sources)}-{args.replicate_idx}'
    else:
        data_run_and_replicate_name = f'{args.target_dataset}-{args.replicate_idx}'

    data_run_filter = (
        f"tags.mlflow.runName = '{data_run_and_replicate_name}' and "
        f"tags.mlflow.parentRunId = '{exp_type_run.info.run_id}'"
    )
    data_runs = client.search_runs(experiment_ids=[experiment_id], filter_string=data_run_filter)

    if not data_runs:
        print(f"Creating new data run: {data_run_and_replicate_name}")
        data_run = client.create_run(
            experiment_id,
            run_name=data_run_and_replicate_name,
            tags={
                "mlflow.parentRunId": exp_type_run.info.run_id,
                "data_run_name": data_run_and_replicate_name
            }
        )
    else:
        print(f"Reusing existing data run: {data_run_and_replicate_name}")
        data_run = data_runs[0]  # Take the first RUNNING run

    # Use the runs
    with mlflow.start_run(run_id=exp_type_run.info.run_id):
        with mlflow.start_run(run_id=data_run.info.run_id, nested=True):
            print(f"Running {data_run_and_replicate_name}")

            mlflow.set_tag("ignore_sources", args.ignore_sources)
            mlflow.set_tag("outdir", args.outdir)
            mlflow.set_tag("hostname", socket.gethostname())
            mlflow.set_tag("PID", os.getpid())

            ## Log validation cell IDs
            # Save both lists in a single pickle file
            cell_ids_data = {
                'valid_cell_ids_rna': valid_cell_ids_rna,
                'valid_cell_ids_atac': valid_cell_ids_atac
            }
            
            cell_ids_pkl_path = os.path.join(args.outdir, 'valid_cell_ids.pkl')
            with open(cell_ids_pkl_path, 'wb') as f:
                pickle.dump(cell_ids_data, f)
            
            # Log the single pickle file as artifact
            mlflow.log_artifact(cell_ids_pkl_path, 'valid_cell_ids.pkl')

            hyperparameters = get_clip_hparams(context='student')
            default_hyperparameters = {k: hyperparameters[k]['default'] for k in hyperparameters}

            ## student architecture overrides
            if args.dropout_p is not None:
                default_hyperparameters['dropout_p'] = args.dropout_p
            if args.final_dropout_position is not None:
                default_hyperparameters['final_dropout_position'] = args.final_dropout_position
            if args.final_activation is not None:
                default_hyperparameters['final_activation'] = args.final_activation
            if args.num_units is not None:
                default_hyperparameters['num_units'] = args.num_units
            if args.num_layers is not None:
                default_hyperparameters['num_layers'] = args.num_layers
            if args.distil_lambda is not None:
                default_hyperparameters['distil_lambda'] = args.distil_lambda
            if args.fixed_temperatures:
                T1 = float(np.log(np.expm1(1.)))  # temperatures are passed through softplus, so softplus(T1) = 1
                default_hyperparameters.update(student_temperature=T1, teacher_temperature=T1, weights_temperature=T1, learn_temperatures=False)
            if args.mmd_weight is not None:
                default_hyperparameters['mmd_weight'] = args.mmd_weight
                default_hyperparameters['mmd_clean'] = args.mmd_clean
                if args.mmd_sigmas is not None:
                    default_hyperparameters['mmd_sigmas'] = args.mmd_sigmas
            if args.batch_mmd is not None:
                default_hyperparameters['batch_mmd'] = args.batch_mmd
                default_hyperparameters['mmd_clean'] = args.mmd_clean
                if args.mmd_sigmas is not None:
                    default_hyperparameters['mmd_sigmas'] = args.mmd_sigmas
                if args.batch_mmd_keys is not None:
                    default_hyperparameters['batch_mmd_keys'] = args.batch_mmd_keys
            if args.align_teacher_weighting is not None:
                default_hyperparameters['align_teacher_weighting'] = args.align_teacher_weighting
            if args.teacher_weights_json is not None:
                with open(args.teacher_weights_json) as f:
                    default_hyperparameters['ensemble_weights'] = {k: float(v) for k, v in json.load(f).items() if not k.startswith('_')}
                print(f"Fixed teacher weights: {default_hyperparameters['ensemble_weights']}")
            if args.hparams_json is not None:
                with open(args.hparams_json) as f:
                    default_hyperparameters.update({k: v for k, v in json.load(f).items() if not k.startswith('_')})
                print(f'Student hyperparameters from {args.hparams_json}: {default_hyperparameters}')

            if not args.tune_hyperparameters:

                student_model, metrics_dict = run_ECLARE(
                    **run_args,
                    student_model=eclare_student_model,
                    ordinal_model=ordinal_model,
                    params=default_hyperparameters,
                    device=device
                    )

                model_str = "trained_model"

            elif args.tune_hyperparameters:

                optuna.logging.set_verbosity(optuna.logging.ERROR)
                best_params = tune_ECLARE(args, experiment_id, run_args, device)

                ## run best model
                run_args['trial'] = None
                run_args['args'].total_epochs = 10
                student_model, _ = run_ECLARE(**run_args, student_model=eclare_student_model, ordinal_model=ordinal_model, params=best_params, device=device)
                model_str = "best_model"

            ## infer signature
            x = student_rna_valid_loader.dataset.adatas[0].X[0].toarray()
            params = best_params if args.tune_hyperparameters else default_hyperparameters
            num_units = best_params['num_units'] if args.tune_hyperparameters else default_hyperparameters['num_units']
            
            #signature = mlflow.models.signature.infer_signature(x.cpu().numpy(), model(x, 0)[0].detach().cpu().numpy()) ## TODO: check if can have multiple output signatures
            #param_specs_list = [ParamSpec(name=k, dtype=v.dtype, default=default_hyperparameters[k]) for k, v in params.items()]

            signature = ModelSignature(
                inputs=Schema([TensorSpec(name="cell", type=x.dtype, shape=(-1, None))]),
                outputs=Schema([
                        TensorSpec(name="latent", type=x.dtype, shape=(-1, num_units)),
                        TensorSpec(name="recon", type=x.dtype, shape=(-1, None)),
                    ]),
                #params=ParamSchema(param_specs_list)
            )

            ## script model
            script_model = torch.jit.script(student_model)

            ## create metadata dict
            metadata = {
                "modalities": ["rna", "atac"],
                "modality_feature_sizes": [n_genes, n_peaks],
                "genes_by_peaks_str": args.genes_by_peaks_str,
                "source_dataset": args.source_dataset,
                "target_dataset": args.target_dataset,
            }

            ## log model with mlflow.pytorch.log_model
            log_model(script_model,
                model_str,
                signature=signature,
                metadata=metadata)
                #input_example=x,

            ## save both model uri and file uri
            file_uri = get_artifact_uri(model_str)
            run_id = mlflow.active_run().info.run_id
            runs_uri = f"runs:/{run_id}/{model_str}"

            with open(os.path.join(args.outdir, 'model_uri.txt'), 'w') as f:
                f.write(f"{runs_uri}\n")
                f.write(f"{file_uri}\n")

            ## create umap embeddings
            student_rna_cells, student_rna_labels, student_rna_batches = fetch_data_from_loader_light(student_rna_valid_loader, subsample=args.valid_subsample, shuffle=False)
            student_atac_cells, student_atac_labels, student_atac_batches = fetch_data_from_loader_light(student_atac_valid_loader, subsample=args.valid_subsample, shuffle=False)

            rna_latents = student_model(student_rna_cells.to(device), modality=0)[0].detach().cpu().numpy()
            atac_latents = student_model(student_atac_cells.to(device), modality=1)[0].detach().cpu().numpy()

            color_map_ct = create_celltype_palette(student_rna_labels, student_atac_labels, plot_color_palette=False)

            rna_condition = ['nan'] * len(student_rna_labels)
            atac_condition = ['nan'] * len(student_atac_labels)
            '''
            student_rna_valid_adata = student_rna_valid_loader.dataset.adatas[0]
            student_atac_valid_adata = student_atac_valid_loader.dataset.adatas[0]

            if args.target_dataset == 'MDD':
                student_rna_valid_adata = student_rna_valid_adata[::2].copy()
                student_atac_valid_adata = student_atac_valid_adata[::2].copy()

            rna_latents, atac_latents = get_latents(student_model, student_rna_valid_adata, student_atac_valid_adata, return_tensor=False)

            rna_celltypes = student_rna_valid_adata.obs['cell_type'].values
            atac_celltypes = student_atac_valid_adata.obs['cell_type'].values
            color_map_ct = create_celltype_palette(rna_celltypes.categories, atac_celltypes.categories, plot_color_palette=False)

            rna_condition = ['nan'] * len(rna_celltypes)
            atac_condition = ['nan'] * len(atac_celltypes)
            '''

            ## save umap embeddings
            umap_embedding, umap_figure, _ = plot_umap_embeddings(rna_latents, atac_latents, student_rna_labels, student_atac_labels, rna_condition, atac_condition, color_map_ct, umap_embedding=None)
            umap_figure.suptitle(f'UMAP embeddings of ECLARE model based on {args.valid_subsample} cells')
            umap_figure.savefig(os.path.join(args.outdir, 'umap_embeddings.png'))
            mlflow.log_figure(umap_figure, 'umap_embeddings.png')

    ## print output directory
    print('\n', args.outdir)
    

# %%