from __future__ import print_function
import numpy as np
import argparse, os, time, random, json
from tqdm import tqdm
import logging
import torch, torchvision
import torch.backends.cudnn as cudnn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torchvision.datasets import *
from replace import clip
from models import prompters
from models.prompters import TokenPrompter,NullPrompter
from models.model import *
from attacks import *
import copy
from utils import accuracy, AverageMeter, ProgressMeter, save_checkpoint
from utils import cosine_lr, convert_models_to_fp32, refine_classname
from utils import load_train_dataset, load_val_datasets, get_text_prompts_train, \
    get_text_prompts_val

import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from patc import PATCController


class ResidualSemanticDecomposition(nn.Module):
    """Training-only RSD adapter on top of the official CLIP image embedding."""

    def __init__(self, dim=512):
        super().__init__()
        self.semantic_residual = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.perturbation_head = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        # SSNI-style clean-reference statistics used by calibrated MCNI.
        # They are buffers so that calibration is reproducible after resume,
        # while remaining outside the optimizer.
        self.register_buffer("mcni_ref_mean", torch.zeros(()))
        self.register_buffer("mcni_ref_var", torch.ones(()))
        self.register_buffer("mcni_ref_initialized", torch.zeros((), dtype=torch.bool))
        nn.init.normal_(self.semantic_residual[-1].weight, std=1e-4)
        nn.init.zeros_(self.semantic_residual[-1].bias)

    def forward(self, features):
        semantic = features + self.semantic_residual(features)
        residual = self.perturbation_head(features)
        return semantic, residual


def image_embedding(model, images, prompt_token=None):
    features = model.encode_image(images, prompt_token)
    if features.ndim == 3:
        features = features[:, 0, :]
    return F.normalize(features.float(), dim=-1)

def parse_option():
    parser = argparse.ArgumentParser('Adapting CLIP for zero-shot adv robustness')
    parser.add_argument('--print_freq', type=int, default=50, help='print frequency')
    parser.add_argument('--save_freq', type=int, default=50, help='save frequency')
    parser.add_argument('--validate_freq', type=int, default=9, help='validate frequency')
    parser.add_argument('--skip_validation', action='store_true',
                        help=('skip the expensive in-training raw-head PGD '
                              'validation; evaluate the final checkpoint separately'))
    parser.add_argument('--batch_size', type=int, default=128, help='batch_size')
    parser.add_argument('--grad_accum_steps', type=int, default=1,
                        help='gradient accumulation; preserves the effective batch size')
    parser.add_argument('--epochs', type=int, default=10, help='number of training epochs')

    # optimization
    parser.add_argument('--Method', type=str, default='FT-clean')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='learning rate')
    parser.add_argument("--weight_decay", type=float, default=0, help="weight decay")
    parser.add_argument("--warmup", type=int, default=1000, help="number of steps to warmup for")
    parser.add_argument('--momentum', type=float, default=0.9, help='momentum')

    # adversarial attack
    parser.add_argument('--train_eps', type=float, default=1, help='momentum')
    parser.add_argument('--train_numsteps', type=int, default=2)
    parser.add_argument('--train_stepsize', type=int, default=1)
    parser.add_argument('--test_eps', type=float, default=1, help='momentum')
    parser.add_argument('--test_numsteps', type=int, default=100)
    parser.add_argument('--test_stepsize', type=int, default=1)

    # model
    parser.add_argument('--patience', type=int, default=1000)
    parser.add_argument('--model', type=str, default='clip')
    parser.add_argument('--arch', type=str, default='vit_b32')
    parser.add_argument('--method', type=str, default='null_patch',
                        choices=['padding', 'random_patch', 'fixed_patch', 'null_patch'],
                        help='choose visual prompting method')
    # parser.add_argument('--prompt_size', type=int, default=30, help='size for visual prompts')
    # parser.add_argument('--add_prompt_size', type=int, default=10, help='size for additional visual prompts')

    # dataset
    parser.add_argument('--root', type=str, default='./data',
                        help='dataset')
    parser.add_argument('--dataset', type=str, default='tinyImageNet',
                        choices=['cifar100', 'ImageNet', 'cifar10', 'tinyImageNet'], help='dataset')
    parser.add_argument('--image_size', type=int, default=224, help='image size')

    # other
    parser.add_argument('--seed', type=int, default=0, help='seed for initializing training')
    parser.add_argument('--model_dir', type=str, default='./save/models',
                        help='path to save models')
    parser.add_argument('--filename', type=str, default=None,
                        help='filename to save')
    parser.add_argument('--trial', type=int, default=1, help='number of trials')
    parser.add_argument('--resume', type=str, default=None,
                        help='path to resume from checkpoint')

    parser.add_argument('--gpu', type=int, default=5, help='gpu to use')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--VPbaseline', type=int, default=True, choices=[True, False])
    parser.add_argument('--attack', choices=['pgd'], default='pgd')
    parser.add_argument('--noimginprop', action='store_true')
    
    #FT
    parser.add_argument('--last_num_ft', type=int, default=0)
    parser.add_argument('--adaptation_method', type=str, default='FT', choices=['VPT','FT'],
                        help='choose visual adaptation method')
    parser.add_argument('--testdata', type=str,  nargs='+',default=None)

    # PARD-CLIP additions.  All are disabled by default so the official
    # FT/FT-Adv code path remains unchanged.
    parser.add_argument('--enable_rsd', action='store_true')
    parser.add_argument('--enable_mcni', action='store_true')
    parser.add_argument('--enable_patc', action='store_true',
                        help='enable the training-only PPO controller')
    parser.add_argument('--enable_semantic_attack', action='store_true',
                        help=('construct a second, independent white-box PGD '
                              'instance against the RSD semantic output'))
    parser.add_argument('--semantic_attack_numsteps', type=int, default=0,
                        help=('semantic-head PGD steps; 0 reuses train_numsteps'))
    parser.add_argument('--rsd_weight', type=float, default=0.05)
    parser.add_argument('--semantic_ce_weight', type=float, default=0.20)
    parser.add_argument('--rsd_vector_losses', action='store_true',
                        help=('use per-sample vector energies instead of '
                              'dimension-averaged MSE for RSD constraints'))
    parser.add_argument('--residual_routing_weight', type=float, default=0.0,
                        help=('align the adversarial residual change with the '
                              'actual image-feature perturbation'))
    parser.add_argument('--semantic_margin_weight', type=float, default=0.0)
    parser.add_argument('--semantic_margin', type=float, default=0.10)
    parser.add_argument('--semantic_preservation_weight', type=float, default=0.0,
                        help='cosine preservation of clean semantic features')
    parser.add_argument('--adv_teacher_anchor_weight', type=float, default=0.0,
                        help=('anchor adversarial semantic features to the '
                              'frozen teacher clean feature'))
    parser.add_argument('--reconstruction_weight', type=float, default=1.0)
    parser.add_argument('--anchor_weight', type=float, default=0.05)
    parser.add_argument('--raw_anchor_weight', type=float, default=0.0,
                        help=('cosine feature preservation against the frozen CLIP '
                              'teacher, applied outside the RSD loss multiplier'))
    parser.add_argument('--mcni_weight', type=float, default=0.10)
    parser.add_argument('--mcni_noise_scale', type=float, default=0.005)
    parser.add_argument('--mcni_noise_max', type=float, default=1.0 / 255.0)
    parser.add_argument('--mcni_mode', type=str, default='legacy',
                        choices=['legacy', 'ssni', 'absolute', 'expected',
                                 'inverse', 'uniform', 'random'],
                        help=('noise allocation: legacy alignment drop; absolute frozen-teacher '
                              'mismatch (ssni is an alias); expected mismatch along '
                              'the clean--adversarial path; inverse; uniform; or random'))
    parser.add_argument('--mcni_noise_floor', type=float, default=0.10 / 255.0)
    parser.add_argument('--mcni_temperature', type=float, default=1.0)
    parser.add_argument('--mcni_reference_momentum', type=float, default=0.99)
    parser.add_argument('--mcni_warmup_epochs', type=int, default=1)
    parser.add_argument('--mcni_raw_ce_weight', type=float, default=0.5)
    parser.add_argument('--mcni_target_gate_mean', type=float, default=0.5,
                        help=('match mean local noise allocation across MCNI policies; '
                              'a negative value disables mean matching'))
    parser.add_argument('--mcni_label_ce_weight', type=float, default=0.25,
                        help='label CE contribution inside the MCNI view objective')
    parser.add_argument('--mcni_consistency_weight', type=float, default=1.0,
                        help='frozen-teacher semantic consistency contribution')
    parser.add_argument('--mcni_noise_center', type=str, default='adversarial',
                        choices=['adversarial', 'clean', 'interior'],
                        help=('center the MCNI view at the PGD point, clean image, '
                              'or a scaled interior PGD point'))
    parser.add_argument('--mcni_interior_scale', type=float, default=0.5,
                        help='PGD-delta scale used by the interior MCNI center')
    parser.add_argument('--mcni_loss_gate_weighting', action='store_true',
                        help='use detached difficulty gates as per-sample MCNI loss weights')
    parser.add_argument('--mcni_gate_power', type=float, default=1.0,
                        help='power applied to per-sample difficulty loss weights')
    parser.add_argument('--mcni_noise_candidates', type=int, default=1,
                        help=('number of random MCNI directions sampled per image; '
                              'the current semantic-loss worst case is retained'))
    parser.add_argument('--mcni_student_consistency_weight', type=float, default=0.0,
                        help='semantic invariance between clean and MCNI student views')
    parser.add_argument('--mcni_noisy_reconstruction_weight', type=float, default=0.0,
                        help='RSD reconstruction weight on the MCNI view')
    parser.add_argument('--mcni_residual_routing_weight', type=float, default=0.0,
                        help='route MCNI-induced feature changes into the RSD residual')
    parser.add_argument('--mcni_diagnostics', action='store_true',
                        help='log MCNI noise survival, loss share, and gradient share')
    parser.add_argument('--mcni_diag_freq', type=int, default=50,
                        help='batches between MCNI diagnostic measurements')
    parser.add_argument('--mcni_diag_max_batches', type=int, default=4,
                        help='maximum diagnostic measurements per epoch')
    # PATC controls bounded multipliers rather than replacing any objective.
    parser.add_argument('--patc_warmup_epochs', type=int, default=1)
    parser.add_argument('--patc_lr', type=float, default=3e-4)
    parser.add_argument('--patc_gamma', type=float, default=0.99)
    parser.add_argument('--patc_clip_eps', type=float, default=0.2)
    parser.add_argument('--patc_rollout_size', type=int, default=20)
    parser.add_argument('--patc_ppo_epochs', type=int, default=4)
    parser.add_argument('--patc_ema_decay', type=float, default=0.9)
    parser.add_argument('--patc_clean_min', type=float, default=0.5)
    parser.add_argument('--patc_clean_max', type=float, default=1.5)
    parser.add_argument('--patc_adv_min', type=float, default=1.0)
    parser.add_argument('--patc_adv_max', type=float, default=2.5)
    parser.add_argument('--patc_sep_min', type=float, default=0.5)
    parser.add_argument('--patc_sep_max', type=float, default=2.0)
    parser.add_argument('--patc_lr_min', type=float, default=0.75)
    parser.add_argument('--patc_lr_max', type=float, default=1.25)
    parser.add_argument('--patc_noise_min', type=float, default=0.10 / 255.0)
    parser.add_argument('--patc_noise_max', type=float, default=1.0 / 255.0)
    parser.add_argument('--patc_reward_adv_multiplier', type=float, default=1.0)
    parser.add_argument('--patc_clean_dominance_penalty', type=float, default=0.5)
    parser.add_argument('--patc_log_freq', type=int, default=50)
    parser.add_argument('--patc_block_steps', type=int, default=20,
                        help='optimizer steps controlled by one PPO action')
    parser.add_argument('--patc_probe_size', type=int, default=32)
    parser.add_argument('--patc_probe_attack_steps', type=int, default=2)
    parser.add_argument('--patc_probe_accuracy_weight', type=float, default=0.25)
    parser.add_argument('--patc_clean_drop_penalty', type=float, default=1.0)
    parser.add_argument('--patc_control_noise', action='store_true',
                        help='allow PATC to vary MCNI noise; fixed by default')
    parser.add_argument('--max_train_batches', type=int, default=0,
                        help='stop each training epoch after this many batches; 0 disables')
    args = parser.parse_args()

    args.filename = '{}_{}_{}_{}_lr-{}_decay-{}_bsz-{}_warmup-{}_trial-{}'. \
        format(args.Method,args.dataset, args.model, args.arch, args.learning_rate, args.weight_decay, args.batch_size, args.warmup, args.trial)
    return args
    
best_acc1 = 0
def main():
    global best_acc1, device, logger
    args = parse_option()
    device = torch.device("cuda:{}".format(args.gpu))
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    log_dir = './save/loggers/'
    os.makedirs(log_dir, exist_ok=True)
    file_handler = logging.FileHandler(os.path.join(log_dir,f'{args.filename}.log'))
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s [%(filename)s] => %(message)s")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    args.train_eps = args.train_eps / 255.
    args.test_eps = args.test_eps / 255.
    args.train_stepsize = args.train_stepsize / 255.
    args.test_stepsize = args.test_stepsize / 255.
    args_dict = vars(args)
    for key, value in args_dict.items():
        print(f'{key}: {value}')
        logger.info(f'{key}: {value}')

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
    """create model"""
    if args.adaptation_method == 'VPT':
        add_prompt_len = args.add_prompt_size
    else:
        add_prompt_len = 0
    print(" create model")
    model, preprocess = clip.load('ViT-B/32', device, jit=False, prompt_len=add_prompt_len)

    convert_models_to_fp32(model)
    model = model.to(device)
    frozen_model = copy.deepcopy(model).to(device)
    rsd = ResidualSemanticDecomposition().to(device) if args.enable_rsd else None
    
    model.eval()
    frozen_model.eval() 
    
    """define criterion and optimizer"""
    if args.adaptation_method == 'VPT':
        prompter = prompters.__dict__[args.method](args).to(device)
        add_prompter = TokenPrompter(args.add_prompt_size).to(device)
        optimizer = torch.optim.SGD(list(prompter.parameters()) + list(add_prompter.parameters()),
                                lr=args.learning_rate,
                                momentum=args.momentum,
                                weight_decay=args.weight_decay)
    else:
        prompter = NullPrompter().to(device)
        add_prompter = TokenPrompter(0).to(device)
        if args.last_num_ft == 0:
            trainable = list(model.visual.parameters())
            if rsd is not None:
                trainable += list(rsd.parameters())
            optimizer = torch.optim.SGD(trainable,
                                        lr=args.learning_rate,
                                        momentum=args.momentum,
                                        weight_decay=args.weight_decay)
        else:
            trainable = list(model.visual.parameters())[-args.last_num_ft:]
            if rsd is not None:
                trainable += list(rsd.parameters())
            optimizer = torch.optim.SGD(trainable,
                                        lr=args.learning_rate,
                                        momentum=args.momentum,
                                        weight_decay=args.weight_decay)

    if args.enable_patc and rsd is None:
        raise ValueError("--enable_patc requires --enable_rsd")
    patc = None
    if args.enable_patc:
        patc = PATCController(
            device=device,
            lr=args.patc_lr,
            gamma=args.patc_gamma,
            clip_eps=args.patc_clip_eps,
            rollout_size=args.patc_rollout_size,
            ppo_epochs=args.patc_ppo_epochs,
            ema_decay=args.patc_ema_decay,
            clean_range=(args.patc_clean_min, args.patc_clean_max),
            adv_range=(args.patc_adv_min, args.patc_adv_max),
            sep_range=(args.patc_sep_min, args.patc_sep_max),
            lr_range=(args.patc_lr_min, args.patc_lr_max),
            noise_range=(args.patc_noise_min, args.patc_noise_max),
            reward_adv_multiplier=args.patc_reward_adv_multiplier,
            clean_dominance_penalty=args.patc_clean_dominance_penalty,
            control_noise=args.patc_control_noise,
            fixed_noise_max=args.mcni_noise_max,
        )
    
    """Load the pre-trained model"""
    args.start_epoch = 0
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            if args.gpu is None:
                checkpoint = torch.load(args.resume)
            else:
                loc = 'cuda:{}'.format(args.gpu)
                checkpoint = torch.load(args.resume, map_location=loc)
            args.start_epoch = checkpoint['epoch']
            best_acc1 = checkpoint['best_acc1']

            if 'vision_encoder_state_dict' in checkpoint.keys():
                model.visual.load_state_dict(checkpoint['vision_encoder_state_dict'], strict=False)
            else:
                prompter.load_state_dict(checkpoint['state_dict'])
                add_prompter.load_state_dict(checkpoint['add_prompter'])
            if rsd is not None and checkpoint.get('separator_state_dict'):
                rsd.load_state_dict(
                    checkpoint['separator_state_dict'], strict=False
                )
            if checkpoint.get('state_dict'):
                prompter.load_state_dict(checkpoint['state_dict'], strict=False)
            if checkpoint.get('add_prompter'):
                add_prompter.load_state_dict(
                    checkpoint['add_prompter'], strict=False
                )
            if checkpoint.get('optimizer'):
                optimizer.load_state_dict(checkpoint['optimizer'])
            if patc is not None and checkpoint.get('patc_state_dict'):
                patc.load_state_dict(checkpoint['patc_state_dict'])
            print("=> loaded checkpoint '{}' (epoch {})".format(args.resume, checkpoint['epoch']))
            logger.info("loaded checkpoint '{}' (epoch {})".format(args.resume, checkpoint['epoch']))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))

    template = 'This is a photo of a {}'
    print(f'template: {template}')


    """load training dataset"""
    train_dataset = load_train_dataset(args)
    
    """load val dataset(s)"""
    val_dataset_name = args.testdata or ['tinyImageNet']
    val_dataset_list = load_val_datasets(args, val_dataset_name)

    """create dataloaders"""
    train_sampler = None
    val_sampler = None

    train_loader = DataLoader(train_dataset,
                              batch_size=args.batch_size, pin_memory=True,
                               shuffle=True, sampler=train_sampler)

    val_loader_list = [DataLoader(each,
                                  batch_size=args.batch_size*2, pin_memory=True,
                                  shuffle=False, sampler=val_sampler) for each in
                       val_dataset_list]

    """get text prompts for training/val"""
    texts_train = get_text_prompts_train(args, train_dataset, template=template)
    texts_list = get_text_prompts_val(val_dataset_list, val_dataset_name, template=template)
    
    scaler = GradScaler()
    total_steps = (
        (len(train_loader) + args.grad_accum_steps - 1)
        // args.grad_accum_steps
    ) * args.epochs
    scheduler = cosine_lr(optimizer, args.learning_rate, args.warmup, total_steps)

    cudnn.benchmark = True
    args.model_folder = os.path.join(args.model_dir, args.filename)
    if not os.path.isdir(args.model_folder):
        os.makedirs(args.model_folder)

    epochs_since_improvement = 0
    
    
    """training"""
    acc1_mean = best_acc1
    for epoch in range(args.start_epoch, args.epochs):
        # train for one epoch
        
        train(train_loader, texts_train, model,frozen_model, rsd, prompter,
              add_prompter, optimizer, scheduler, scaler, patc, epoch, args)
        
        # evaluate on validation set
        if not args.skip_validation and epoch % args.validate_freq == 0:
            acc1_mean = validate(val_loader_list, val_dataset_name, texts_list, model,frozen_model,optimizer, device,
                                 prompter, add_prompter, args)

        # remember best acc@1 and save checkpoint
        is_best = acc1_mean > best_acc1
        best_acc1 = max(acc1_mean, best_acc1)

        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': prompter.state_dict(),
            'add_prompter': add_prompter.state_dict(),
            'best_acc1': best_acc1,
            'optimizer': optimizer.state_dict(),
            'vision_encoder_state_dict':model.visual.state_dict(),
            'separator_state_dict': rsd.state_dict() if rsd is not None else {},
            'patc_state_dict': patc.state_dict() if patc is not None else {},
            'training_args': vars(args),
            'checkpoint_format': 'pard_clip_ft_v2',
        }, args, is_best=is_best)

        if is_best:
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1
            print(f"There's no improvement for {epochs_since_improvement} epochs.")
            logger.info(f"There's no improvement for {epochs_since_improvement} epochs.")
            if epochs_since_improvement >= args.patience:
                print("The training halted by early stopping criterion.")
                logger.info("The training halted by early stopping criterion.")
                break

"""train function"""
def _gradient_comparison(weighted_mcni, non_mcni, named_params):
    """Compare MCNI and non-MCNI gradients on RSD and the last visual block."""
    selected = []
    groups = []
    for name, parameter in named_params:
        if not parameter.requires_grad:
            continue
        if name.startswith('rsd.'):
            selected.append(parameter)
            groups.append('rsd')
        elif name.startswith('visual.') and (
            'transformer.resblocks.11.' in name
            or name.startswith('visual.ln_post.')
            or name == 'visual.proj'
        ):
            selected.append(parameter)
            groups.append('visual_last')

    if not selected or not weighted_mcni.requires_grad:
        return {}

    mcni_grads = torch.autograd.grad(
        weighted_mcni, selected, retain_graph=True, allow_unused=True
    )
    other_grads = torch.autograd.grad(
        non_mcni, selected, retain_graph=True, allow_unused=True
    )

    result = {}
    for group_name in ('visual_last', 'rsd', 'combined'):
        mcni_sq = torch.zeros((), device=weighted_mcni.device)
        other_sq = torch.zeros((), device=weighted_mcni.device)
        total_sq = torch.zeros((), device=weighted_mcni.device)
        dot = torch.zeros((), device=weighted_mcni.device)
        used = 0
        for label, gm, go in zip(groups, mcni_grads, other_grads):
            if group_name != 'combined' and label != group_name:
                continue
            if gm is None and go is None:
                continue
            if gm is None:
                gm = torch.zeros_like(go)
            if go is None:
                go = torch.zeros_like(gm)
            gm = gm.float()
            go = go.float()
            mcni_sq += gm.square().sum()
            other_sq += go.square().sum()
            total_sq += (gm + go).square().sum()
            dot += (gm * go).sum()
            used += gm.numel()
        if used:
            mcni_norm = mcni_sq.sqrt()
            other_norm = other_sq.sqrt()
            total_norm = total_sq.sqrt()
            result[group_name] = {
                'parameter_count': used,
                'mcni_grad_norm': mcni_norm.item(),
                'non_mcni_grad_norm': other_norm.item(),
                'total_grad_norm': total_norm.item(),
                'mcni_to_non_mcni': (
                    mcni_norm / other_norm.clamp_min(1e-12)
                ).item(),
                'mcni_to_total': (
                    mcni_norm / total_norm.clamp_min(1e-12)
                ).item(),
                'gradient_cosine': (
                    dot / (mcni_norm * other_norm).clamp_min(1e-12)
                ).item(),
            }
    return result


def _patc_probe_metrics(
    probe_images, probe_target, text_tokens, model, rsd, prompt_token, args
):
    """Deterministic semantic-head clean/PGD probe for causal PATC reward."""
    visual_was_training = model.visual.training
    rsd_was_training = rsd.training
    model.visual.eval()
    rsd.eval()

    with torch.no_grad():
        text_features = F.normalize(
            model.encode_text(text_tokens).float(), dim=-1
        )
        semantic_scale = model.logit_scale.exp().clamp(max=100.0)

    delta = torch.zeros_like(probe_images, requires_grad=True)
    for _ in range(max(args.patc_probe_attack_steps, 1)):
        adv_images = (probe_images + delta).clamp(0.0, 1.0)
        adv_tmp = clip_img_preprocessing(adv_images, device)
        adv_features = image_embedding(model, adv_tmp, prompt_token)
        adv_semantic, _ = rsd(adv_features)
        adv_semantic = F.normalize(adv_semantic, dim=-1)
        adv_logits = semantic_scale * (
            adv_semantic @ text_features.t()
        )
        probe_attack_loss = F.cross_entropy(adv_logits, probe_target)
        delta_gradient = torch.autograd.grad(
            probe_attack_loss, delta, only_inputs=True
        )[0]
        delta = (
            delta.detach()
            + args.train_stepsize * delta_gradient.sign()
        ).clamp(-args.train_eps, args.train_eps)
        delta = torch.maximum(
            torch.minimum(delta, 1.0 - probe_images),
            -probe_images,
        ).detach().requires_grad_(True)

    with torch.no_grad():
        clean_tmp = clip_img_preprocessing(probe_images, device)
        adv_tmp = clip_img_preprocessing(
            (probe_images + delta.detach()).clamp(0.0, 1.0), device
        )
        clean_features = image_embedding(model, clean_tmp, prompt_token)
        adv_features = image_embedding(model, adv_tmp, prompt_token)
        clean_semantic, _ = rsd(clean_features)
        adv_semantic, _ = rsd(adv_features)
        clean_logits = semantic_scale * (
            F.normalize(clean_semantic, dim=-1) @ text_features.t()
        )
        adv_logits = semantic_scale * (
            F.normalize(adv_semantic, dim=-1) @ text_features.t()
        )
        metrics = {
            'clean_loss': F.cross_entropy(
                clean_logits, probe_target
            ).item(),
            'adv_loss': F.cross_entropy(
                adv_logits, probe_target
            ).item(),
            'clean_acc': (
                clean_logits.argmax(dim=1) == probe_target
            ).float().mean().mul(100.0).item(),
            'adv_acc': (
                adv_logits.argmax(dim=1) == probe_target
            ).float().mean().mul(100.0).item(),
        }

    model.visual.train(visual_was_training)
    rsd.train(rsd_was_training)
    return metrics


def _patc_probe_reward(before, after, args):
    clean_gain = (
        before['clean_loss'] - after['clean_loss']
    ) / max(abs(before['clean_loss']), 1e-6)
    adv_gain = (
        before['adv_loss'] - after['adv_loss']
    ) / max(abs(before['adv_loss']), 1e-6)
    clean_acc_gain = (
        after['clean_acc'] - before['clean_acc']
    ) / 100.0
    adv_acc_gain = (
        after['adv_acc'] - before['adv_acc']
    ) / 100.0
    reward = (
        clean_gain
        + args.patc_reward_adv_multiplier * adv_gain
        + args.patc_probe_accuracy_weight * (
            clean_acc_gain
            + args.patc_reward_adv_multiplier * adv_acc_gain
        )
        - args.patc_clean_drop_penalty * max(-clean_acc_gain, 0.0)
    )
    return reward, {
        'clean_loss_gain': clean_gain,
        'adv_loss_gain': adv_gain,
        'clean_acc_gain': clean_acc_gain,
        'adv_acc_gain': adv_acc_gain,
    }


def attack_pgd_semantic(
    model, rsd, images, target, text_tokens, prompt_token, alpha,
    attack_iters, epsilon, device,
):
    """Independent L-inf PGD that maximizes the semantic-head class CE."""
    delta = torch.empty_like(images).uniform_(-epsilon, epsilon)
    delta = torch.maximum(
        torch.minimum(delta, 1.0 - images), -images
    ).detach()
    text_features = F.normalize(
        model.encode_text(text_tokens).float(), dim=-1
    ).detach()
    logit_scale = model.logit_scale.exp().detach().clamp(max=100.0)

    for _ in range(attack_iters):
        delta.requires_grad_(True)
        adversarial_tmp = clip_img_preprocessing(
            (images + delta).clamp(0.0, 1.0), device
        )
        features = image_embedding(model, adversarial_tmp, prompt_token)
        semantic, _ = rsd(features)
        semantic = F.normalize(semantic, dim=-1)
        loss = F.cross_entropy(
            logit_scale * (semantic @ text_features.t()), target
        )
        gradient = torch.autograd.grad(
            loss, delta, only_inputs=True
        )[0].detach()
        delta = (delta.detach() + alpha * gradient.sign()).clamp(
            -epsilon, epsilon
        )
        delta = torch.maximum(
            torch.minimum(delta, 1.0 - images), -images
        ).detach()
    return delta


def train(train_loader, texts, model,frozen_model, rsd, prompter, add_prompter,
          optimizer, scheduler, scaler, patc, epoch, args):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    progress = ProgressMeter(
        len(train_loader),
        [batch_time, data_time, losses, top1],
        prefix="Epoch: [{}]".format(epoch))
    
    """switch to train mode"""
    prompter.train()
    add_prompter.train()
    model.visual.train()
    if rsd is not None:
        rsd.train()
    num_batches_per_epoch = len(train_loader)

    alpha = args.train_stepsize
    attack_iters = args.train_numsteps

    end = time.time()
    optimizer.zero_grad(set_to_none=True)
    diagnostic_batches = 0
    active_patc_action = None
    patc_probe_images = None
    patc_probe_target = None
    patc_probe_before = None
    patc_block_start = 0
    for i, (images, target) in enumerate(tqdm(train_loader)):

        # measure data loading time
        data_time.update(time.time() - end)
        BATCH_SIZE = images.size(0)

        # adjust learning rate
        optimizer_steps_per_epoch = (
            num_batches_per_epoch + args.grad_accum_steps - 1
        ) // args.grad_accum_steps
        optimizer_step = (
            optimizer_steps_per_epoch * epoch + i // args.grad_accum_steps
        )
        scheduler(optimizer_step)

        images = images.to(device)
        target = target.to(device)
        text_tokens = clip.tokenize(texts).to(device)
        current_mcni_noise_max = args.mcni_noise_max
        patc_action = None
        if patc is not None and epoch >= args.patc_warmup_epochs:
            if patc_probe_images is None:
                probe_size = min(args.patc_probe_size, images.size(0))
                patc_probe_images = images[:probe_size].detach().clone()
                patc_probe_target = target[:probe_size].detach().clone()
                probe_prompt_token = add_prompter()
                patc_probe_before = _patc_probe_metrics(
                    patc_probe_images, patc_probe_target, text_tokens,
                    model, rsd, probe_prompt_token, args
                )
                training_progress = (
                    epoch * num_batches_per_epoch + i
                ) / max(args.epochs * num_batches_per_epoch - 1, 1)
                active_patc_action = patc.sample(
                    training_progress, patc_probe_before
                )
                patc_block_start = i
            patc_action = active_patc_action
            current_mcni_noise_max = patc_action.noise_max
            for parameter_group in optimizer.param_groups:
                parameter_group['lr'] *= patc_action.lr_multiplier
        

        # with automatic mixed precision
        with autocast():
            """Build adversarial example"""
            clean_tmp = clip_img_preprocessing(images,device)
            prompt_token = add_prompter()
            if not args.VPbaseline:
                raw_delta = attack_pgd(
                    prompter, model, add_prompter, images, target, text_tokens,
                    alpha, attack_iters, 'l_inf', device=device, args=args,
                    epsilon=args.train_eps
                )
                raw_tmp = clip_img_preprocessing(images + raw_delta, device)
                if args.enable_semantic_attack and rsd is not None:
                    semantic_steps = (
                        args.semantic_attack_numsteps
                        if args.semantic_attack_numsteps > 0
                        else attack_iters
                    )
                    semantic_delta = attack_pgd_semantic(
                        model, rsd, images, target, text_tokens, prompt_token,
                        alpha=alpha, attack_iters=semantic_steps,
                        epsilon=args.train_eps, device=device,
                    )
                    semantic_tmp = clip_img_preprocessing(
                        images + semantic_delta, device
                    )
                else:
                    semantic_delta = raw_delta
                    semantic_tmp = raw_tmp
                # Raw FT-Adv and semantic RSD objectives now receive their own
                # adversarial views.  MCNI is centered on the semantic attack.
                tmp = raw_tmp
                delta = semantic_delta
            else:
                tmp = clip_img_preprocessing(images,device)
                semantic_tmp = tmp
                delta = torch.zeros_like(images)

            prompted_images = prompter(tmp)
            ground_truth = torch.arange(BATCH_SIZE, dtype=torch.long, device=device)
            
            output, text_logits, scale_text_embed = multiGPU_CLIP(
                model, prompted_images, text_tokens, target, device, prompt_token
            )
            CrossEntropyLoss = torch.nn.CrossEntropyLoss().to(device)
            loss_img = CrossEntropyLoss(output[:,target], ground_truth)
            loss_txt = CrossEntropyLoss(text_logits[target,:], ground_truth)
            loss = (loss_img + loss_txt) / 2
            loss_adv_objective = loss

            # Keep the official FT-Adv raw objective above intact.  PARD
            # contributes only auxiliary feature-level gradients during training.
            mcni_noise_stats = None
            if rsd is not None:
                with torch.no_grad():
                    teacher_clean = image_embedding(frozen_model, clean_tmp, prompt_token)

                f_clean = image_embedding(model, clean_tmp, prompt_token)
                f_adv = image_embedding(model, semantic_tmp, prompt_token)
                z_clean, r_clean = rsd(f_clean)
                z_adv, r_adv = rsd(f_adv)
                z_clean = F.normalize(z_clean, dim=-1)
                z_adv = F.normalize(z_adv, dim=-1)

                text_features = F.normalize(scale_text_embed.float(), dim=-1)
                semantic_scale = model.logit_scale.exp().clamp(max=100.0)
                loss_semantic_clean = CrossEntropyLoss(
                    semantic_scale * (z_clean @ text_features.t()), target
                )
                loss_semantic_adv = CrossEntropyLoss(
                    semantic_scale * (z_adv @ text_features.t()), target
                )
                if args.rsd_vector_losses:
                    loss_invariance = (
                        z_clean - z_adv
                    ).square().sum(-1).mean()
                    loss_sparse = 0.5 * (
                        r_clean.square().sum(-1).mean()
                        + r_adv.square().sum(-1).mean()
                    )
                else:
                    loss_invariance = F.mse_loss(z_clean, z_adv)
                    loss_sparse = 0.5 * (
                        r_clean.pow(2).mean() + r_adv.pow(2).mean()
                    )
                loss_orthogonal = 0.5 * (
                    (F.normalize(z_clean, dim=-1) * F.normalize(r_clean, dim=-1)).sum(-1).pow(2).mean()
                    + (F.normalize(z_adv, dim=-1) * F.normalize(r_adv, dim=-1)).sum(-1).pow(2).mean()
                )
                if args.rsd_vector_losses:
                    loss_reconstruction = 0.5 * (
                        (z_clean + r_clean - f_clean).square().sum(-1).mean()
                        + (z_adv + r_adv - f_adv).square().sum(-1).mean()
                    )
                else:
                    loss_reconstruction = 0.5 * (
                        F.mse_loss(z_clean + r_clean, f_clean)
                        + F.mse_loss(z_adv + r_adv, f_adv)
                    )
                loss_anchor = F.mse_loss(z_clean, teacher_clean)
                loss_raw_anchor = (
                    1.0 - F.cosine_similarity(
                        f_clean, teacher_clean.detach(), dim=-1, eps=1e-8
                    )
                ).mean()
                feature_delta_target = (f_adv - f_clean).detach()
                residual_delta = r_adv - r_clean
                valid_route = (
                    feature_delta_target.norm(dim=-1) > 1e-6
                )
                if valid_route.any():
                    route_target = feature_delta_target[valid_route]
                    route_prediction = residual_delta[valid_route]
                    route_direction = (
                        1.0 - F.cosine_similarity(
                            route_prediction, route_target, dim=-1, eps=1e-8
                        )
                    ).mean()
                    route_ratio = (
                        route_prediction.norm(dim=-1)
                        / route_target.norm(dim=-1).clamp_min(1e-6)
                    ).clamp(max=4.0)
                    route_magnitude = F.smooth_l1_loss(
                        route_ratio, torch.ones_like(route_ratio)
                    )
                    loss_residual_routing = (
                        route_direction + route_magnitude
                    )
                else:
                    loss_residual_routing = torch.zeros((), device=device)

                correct_semantic_cosine = (
                    z_adv * text_features[target]
                ).sum(-1)
                all_semantic_cosine = z_adv @ text_features.t()
                wrong_semantic_cosine = all_semantic_cosine.masked_fill(
                    F.one_hot(
                        target, num_classes=all_semantic_cosine.size(1)
                    ).bool(),
                    -torch.inf,
                ).max(dim=1).values
                loss_semantic_margin = F.relu(
                    args.semantic_margin
                    - correct_semantic_cosine
                    + wrong_semantic_cosine
                ).mean()
                loss_semantic_preservation = (
                    1.0 - F.cosine_similarity(
                        z_clean, teacher_clean.detach(), dim=-1, eps=1e-8
                    )
                ).mean()
                loss_adv_teacher_anchor = (
                    1.0 - F.cosine_similarity(
                        z_adv, teacher_clean.detach(), dim=-1, eps=1e-8
                    )
                ).mean()
                loss_rsd = (loss_invariance + loss_sparse + loss_orthogonal
                            + args.reconstruction_weight * loss_reconstruction
                            + args.anchor_weight * loss_anchor
                            + args.residual_routing_weight
                            * loss_residual_routing)

                loss_mcni = torch.zeros((), device=device)
                if args.enable_mcni and epoch >= args.mcni_warmup_epochs:
                    with torch.no_grad():
                        class_text = text_features[target]
                        if args.mcni_mode in {
                            'ssni', 'absolute', 'expected', 'inverse'
                        }:
                            # The difficulty diagnostic shows that absolute
                            # frozen-teacher adversarial mismatch predicts
                            # PGD-100 loss, while clean--adv alignment drop
                            # largely cancels that signal.  Keep a fixed clean
                            # reference and test both allocation directions.
                            teacher_clean_norm = F.normalize(teacher_clean, dim=-1)
                            teacher_adv = image_embedding(
                                frozen_model, semantic_tmp, prompt_token
                            )
                            teacher_adv_norm = F.normalize(teacher_adv, dim=-1)
                            clean_mismatch = 1.0 - (
                                teacher_clean_norm * class_text
                            ).sum(-1)
                            adv_mismatch = 1.0 - (
                                teacher_adv_norm * class_text
                            ).sum(-1)
                            allocation_mismatch = adv_mismatch
                            if args.mcni_mode == 'expected':
                                midpoint_images = images + 0.5 * delta
                                midpoint_tmp = clip_img_preprocessing(
                                    midpoint_images.clamp(0.0, 1.0), device
                                )
                                teacher_mid = image_embedding(
                                    frozen_model, midpoint_tmp, prompt_token
                                )
                                mid_mismatch = 1.0 - (
                                    F.normalize(teacher_mid, dim=-1) * class_text
                                ).sum(-1)
                                allocation_mismatch = (
                                    clean_mismatch + mid_mismatch + adv_mismatch
                                ) / 3.0

                            batch_mean = clean_mismatch.mean()
                            batch_var = clean_mismatch.var(unbiased=False).clamp_min(1e-6)
                            momentum = args.mcni_reference_momentum
                            if not bool(rsd.mcni_ref_initialized.item()):
                                rsd.mcni_ref_mean.copy_(batch_mean)
                                rsd.mcni_ref_var.copy_(batch_var)
                                rsd.mcni_ref_initialized.fill_(True)
                            else:
                                rsd.mcni_ref_mean.mul_(momentum).add_(
                                    batch_mean, alpha=1.0 - momentum
                                )
                                rsd.mcni_ref_var.mul_(momentum).add_(
                                    batch_var, alpha=1.0 - momentum
                                )

                            reference_std = rsd.mcni_ref_var.sqrt().clamp_min(1e-3)
                            standardized = (
                                allocation_mismatch - rsd.mcni_ref_mean
                            ) / reference_std
                            gate = torch.sigmoid(
                                standardized / max(args.mcni_temperature, 1e-4)
                            )
                            if args.mcni_mode == 'inverse':
                                gate = 1.0 - gate

                            # Match average noise allocation across policies so
                            # the experiment tests *where* noise is assigned,
                            # not a hidden change in total noise energy.
                            if args.mcni_target_gate_mean >= 0.0:
                                target_mean = min(max(
                                    args.mcni_target_gate_mean, 0.0
                                ), 1.0)
                                gate = (
                                    gate * target_mean / gate.mean().clamp_min(1e-6)
                                ).clamp(0.0, 1.0)
                            floor = min(args.mcni_noise_floor, current_mcni_noise_max)
                            bound = floor + (
                                current_mcni_noise_max - floor
                            ) * gate
                        elif args.mcni_mode == 'uniform':
                            gate = torch.full_like(
                                target.float(),
                                min(max(args.mcni_target_gate_mean, 0.0), 1.0),
                            )
                            floor = min(args.mcni_noise_floor, current_mcni_noise_max)
                            bound = floor + (
                                current_mcni_noise_max - floor
                            ) * gate
                        elif args.mcni_mode == 'random':
                            gate = torch.rand_like(target.float())
                            if args.mcni_target_gate_mean >= 0.0:
                                target_mean = min(max(
                                    args.mcni_target_gate_mean, 0.0
                                ), 1.0)
                                gate = (
                                    gate * target_mean / gate.mean().clamp_min(1e-6)
                                ).clamp(0.0, 1.0)
                            floor = min(args.mcni_noise_floor, current_mcni_noise_max)
                            bound = floor + (
                                current_mcni_noise_max - floor
                            ) * gate
                        else:
                            alignment_drop = (
                                (f_clean * class_text).sum(-1)
                                - (f_adv * class_text).sum(-1)
                            ).clamp(min=0.0)
                            difficulty = alignment_drop / (
                                alignment_drop.mean() + 1e-6
                            )
                            bound = (
                                difficulty.clamp(0.0, 1.0)
                                * args.mcni_noise_scale
                            )
                            bound = bound.clamp(max=current_mcni_noise_max)

                        bound_4d = bound[:, None, None, None]
                        if args.VPbaseline or args.mcni_noise_center == 'clean':
                            center_delta = torch.zeros_like(images)
                        elif args.mcni_noise_center == 'interior':
                            interior_scale = min(max(
                                args.mcni_interior_scale, 0.0
                            ), 1.0)
                            center_delta = delta * interior_scale
                        else:
                            center_delta = delta

                        # Sampling several bounded directions and retaining the
                        # semantic-loss worst case strengthens MCNI without
                        # changing its declared L_inf radius.
                        candidate_count = max(args.mcni_noise_candidates, 1)
                        noise = None
                        noisy_images = None
                        best_candidate_score = None
                        for _ in range(candidate_count):
                            candidate_noise = (
                                torch.randn_like(images) * bound_4d
                            )
                            candidate_noise = torch.maximum(
                                torch.minimum(candidate_noise, bound_4d),
                                -bound_4d,
                            )
                            candidate_images = (
                                images + center_delta + candidate_noise
                            )

                            # Clean-centered noise is already bounded by its
                            # configured MCNI range. Other centers stay inside
                            # the primary adversarial-training threat set.
                            if (
                                not args.VPbaseline
                                and args.mcni_noise_center != 'clean'
                            ):
                                candidate_delta = (
                                    candidate_images - images
                                ).clamp(
                                    min=-args.train_eps,
                                    max=args.train_eps,
                                )
                                candidate_images = images + candidate_delta
                            candidate_images = candidate_images.clamp(0.0, 1.0)

                            if candidate_count == 1:
                                noise = candidate_noise
                                noisy_images = candidate_images
                                continue

                            candidate_tmp = clip_img_preprocessing(
                                candidate_images, device
                            )
                            candidate_feature = image_embedding(
                                model, candidate_tmp, prompt_token
                            )
                            candidate_semantic, _ = rsd(candidate_feature)
                            candidate_semantic = F.normalize(
                                candidate_semantic, dim=-1
                            )
                            candidate_score = F.cross_entropy(
                                semantic_scale * (
                                    candidate_semantic @ text_features.t()
                                ),
                                target,
                                reduction='none',
                            )
                            if best_candidate_score is None:
                                best_candidate_score = candidate_score
                                noise = candidate_noise
                                noisy_images = candidate_images
                            else:
                                replace = (
                                    candidate_score > best_candidate_score
                                )
                                replace_4d = replace[:, None, None, None]
                                noise = torch.where(
                                    replace_4d, candidate_noise, noise
                                )
                                noisy_images = torch.where(
                                    replace_4d, candidate_images, noisy_images
                                )
                                best_candidate_score = torch.where(
                                    replace,
                                    candidate_score,
                                    best_candidate_score,
                                )

                        if args.mcni_diagnostics:
                            retained_noise = noisy_images - images - center_delta
                            generated_linf = noise.abs().flatten(1).amax(1)
                            retained_linf = retained_noise.abs().flatten(1).amax(1)
                            projection_changed = (
                                (retained_noise - noise).abs() > 1e-7
                            ).float().mean()
                            mcni_noise_stats = {
                                'gate_min': gate.min().item() if 'gate' in locals() else float('nan'),
                                'gate_mean': gate.mean().item() if 'gate' in locals() else float('nan'),
                                'gate_max': gate.max().item() if 'gate' in locals() else float('nan'),
                                'bound_min_over_255': (bound.min() * 255.0).item(),
                                'bound_mean_over_255': (bound.mean() * 255.0).item(),
                                'bound_max_over_255': (bound.max() * 255.0).item(),
                                'generated_abs_mean_over_255': (
                                    noise.abs().mean() * 255.0
                                ).item(),
                                'generated_linf_mean_over_255': (
                                    generated_linf.mean() * 255.0
                                ).item(),
                                'retained_abs_mean_over_255': (
                                    retained_noise.abs().mean() * 255.0
                                ).item(),
                                'retained_linf_mean_over_255': (
                                    retained_linf.mean() * 255.0
                                ).item(),
                                'linf_survival_ratio': (
                                    retained_linf.mean()
                                    / generated_linf.mean().clamp_min(1e-12)
                                ).item(),
                                'projection_changed_fraction': projection_changed.item(),
                            }

                    noisy_tmp = clip_img_preprocessing(noisy_images, device)
                    f_noisy = image_embedding(model, noisy_tmp, prompt_token)
                    z_noisy, r_noisy = rsd(f_noisy)
                    z_noisy = F.normalize(z_noisy, dim=-1)
                    loss_mcni_semantic_per_sample = F.cross_entropy(
                        semantic_scale * (z_noisy @ text_features.t()), target,
                        reduction='none',
                    )
                    loss_mcni_raw_per_sample = F.cross_entropy(
                        semantic_scale * (
                            F.normalize(f_noisy, dim=-1) @ text_features.t()
                        ),
                        target,
                        reduction='none',
                    )
                    loss_mcni_label_per_sample = (
                        loss_mcni_semantic_per_sample
                        + args.mcni_raw_ce_weight * loss_mcni_raw_per_sample
                    ) / (1.0 + args.mcni_raw_ce_weight)
                    # Noise-only CE over-emphasized already difficult samples
                    # in the previous implementation.  Anchor the noised
                    # semantic view to the frozen clean teacher, then retain a
                    # smaller supervised term for source-label discrimination.
                    teacher_target = F.normalize(teacher_clean.detach(), dim=-1)
                    loss_mcni_consistency_per_sample = (
                        1.0 - (z_noisy * teacher_target).sum(-1)
                    )
                    student_target = z_clean.detach()
                    loss_mcni_student_per_sample = (
                        1.0 - (z_noisy * student_target).sum(-1)
                    )
                    loss_mcni_reconstruction_per_sample = (
                        z_noisy + r_noisy - f_noisy
                    ).square().sum(-1)
                    feature_change_target = (f_noisy - f_clean).detach()
                    residual_change = r_noisy - r_clean.detach()
                    loss_mcni_routing_per_sample = (
                        residual_change - feature_change_target
                    ).square().sum(-1)
                    if args.mcni_loss_gate_weighting and 'gate' in locals():
                        sample_weights = gate.detach().clamp_min(1e-4).pow(
                            max(args.mcni_gate_power, 0.0)
                        )
                        sample_weights = (
                            sample_weights
                            / sample_weights.mean().clamp_min(1e-6)
                        )
                    else:
                        sample_weights = torch.ones_like(
                            loss_mcni_consistency_per_sample
                        )
                    loss_mcni_consistency = (
                        sample_weights * loss_mcni_consistency_per_sample
                    ).mean()
                    loss_mcni_label = (
                        sample_weights * loss_mcni_label_per_sample
                    ).mean()
                    loss_mcni_student = (
                        sample_weights * loss_mcni_student_per_sample
                    ).mean()
                    loss_mcni_reconstruction = (
                        sample_weights * loss_mcni_reconstruction_per_sample
                    ).mean()
                    loss_mcni_routing = (
                        sample_weights * loss_mcni_routing_per_sample
                    ).mean()
                    loss_mcni = (
                        args.mcni_consistency_weight * loss_mcni_consistency
                        + args.mcni_label_ce_weight * loss_mcni_label
                        + args.mcni_student_consistency_weight
                        * loss_mcni_student
                        + args.mcni_noisy_reconstruction_weight
                        * loss_mcni_reconstruction
                        + args.mcni_residual_routing_weight
                        * loss_mcni_routing
                    )

                clean_group = (
                    0.5 * args.semantic_ce_weight * loss_semantic_clean
                )
                adv_group = (
                    loss_adv_objective
                    + 0.5 * args.semantic_ce_weight * loss_semantic_adv
                    + args.semantic_margin_weight * loss_semantic_margin
                )
                sep_group = args.rsd_weight * loss_rsd
                preservation_group = (
                    args.raw_anchor_weight * loss_raw_anchor
                    + args.semantic_preservation_weight
                    * loss_semantic_preservation
                    + args.adv_teacher_anchor_weight
                    * loss_adv_teacher_anchor
                )
                if patc_action is None:
                    loss_non_mcni = (
                        clean_group + adv_group + sep_group
                        + preservation_group
                    )
                else:
                    loss_non_mcni = (
                        patc_action.clean_weight * clean_group
                        + patc_action.adv_weight * adv_group
                        + patc_action.sep_weight * sep_group
                        + preservation_group
                    )
                weighted_mcni = args.mcni_weight * loss_mcni
                loss = loss_non_mcni + weighted_mcni

                should_diagnose = (
                    args.mcni_diagnostics
                    and mcni_noise_stats is not None
                    and diagnostic_batches < args.mcni_diag_max_batches
                    and i % max(args.mcni_diag_freq, 1) == 0
                )
                if should_diagnose:
                    named_params = [
                        ('visual.' + name, parameter)
                        for name, parameter in model.visual.named_parameters()
                    ] + [
                        ('rsd.' + name, parameter)
                        for name, parameter in rsd.named_parameters()
                    ]
                    gradient_stats = _gradient_comparison(
                        weighted_mcni, loss_non_mcni, named_params
                    )
                    diagnostic = {
                        'epoch': epoch,
                        'batch': i,
                        'mode': args.mcni_mode,
                        'noise': mcni_noise_stats,
                        'loss': {
                            'base_plus_aux_without_mcni': loss_non_mcni.item(),
                            'mcni_unweighted': loss_mcni.item(),
                            'mcni_weighted': weighted_mcni.item(),
                            'mcni_consistency': loss_mcni_consistency.item(),
                            'mcni_label': loss_mcni_label.item(),
                            'mcni_student': loss_mcni_student.item(),
                            'mcni_reconstruction': loss_mcni_reconstruction.item(),
                            'mcni_routing': loss_mcni_routing.item(),
                            'mcni_fraction_of_total_abs': (
                                weighted_mcni.abs()
                                / (
                                    loss_non_mcni.abs()
                                    + weighted_mcni.abs()
                                ).clamp_min(1e-12)
                            ).item(),
                        },
                        'gradient': gradient_stats,
                    }
                    diagnostic_line = '[MCNI_DIAG] ' + json.dumps(
                        diagnostic, sort_keys=True
                    )
                    print(diagnostic_line, flush=True)
                    logger.info(diagnostic_line)
                    diagnostic_batches += 1
            
            loss_for_backward = loss / args.grad_accum_steps
            scaler.scale(loss_for_backward).backward()

            should_step = (
                (i + 1) % args.grad_accum_steps == 0
                or (i + 1) == num_batches_per_epoch
            )
            if should_step:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        if patc_action is not None:
            end_of_block = (
                (i + 1 - patc_block_start)
                >= max(args.patc_block_steps, 1)
                or (i + 1) == num_batches_per_epoch
                or (
                    args.max_train_batches > 0
                    and (i + 1) >= args.max_train_batches
                )
            )
            if end_of_block:
                probe_prompt_token = add_prompter()
                patc_probe_after = _patc_probe_metrics(
                    patc_probe_images, patc_probe_target, text_tokens,
                    model, rsd, probe_prompt_token, args
                )
                causal_reward, reward_parts = _patc_probe_reward(
                    patc_probe_before, patc_probe_after, args
                )
                patc_metrics = patc.observe_probe_reward(
                    patc_action, causal_reward, patc_probe_after
                )
                patc_record = {
                    'epoch': epoch,
                    'batch': i,
                    'clean_weight': patc_action.clean_weight,
                    'adv_weight': patc_action.adv_weight,
                    'sep_weight': patc_action.sep_weight,
                    'lr_multiplier': patc_action.lr_multiplier,
                    'noise_max_over_255': patc_action.noise_max * 255.0,
                    'probe_before': patc_probe_before,
                    'probe_after': patc_probe_after,
                    **reward_parts,
                    **patc_metrics,
                }
                patc_line = '[PATC] ' + json.dumps(
                    patc_record, sort_keys=True
                )
                print(patc_line, flush=True)
                logger.info(patc_line)
                patc_probe_before = patc_probe_after
                training_progress = (
                    epoch * num_batches_per_epoch + i + 1
                ) / max(args.epochs * num_batches_per_epoch - 1, 1)
                active_patc_action = patc.sample(
                    training_progress, patc_probe_before
                )
                patc_block_start = i + 1
        
        model.logit_scale.data = torch.clamp(model.logit_scale.data, 0, 4.6052)   
        # measure accuracy
        acc1 = accuracy(output, target, topk=(1,))
        losses.update(loss.item(), images.size(0))
        top1.update(acc1[0].item(), images.size(0))

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            entries = progress.display(i)
            logger.info(entries)
            if rsd is not None:
                rsd_record = {
                    'epoch': epoch,
                    'batch': i,
                    'invariance': loss_invariance.item(),
                    'sparse': loss_sparse.item(),
                    'orthogonal': loss_orthogonal.item(),
                    'reconstruction': loss_reconstruction.item(),
                    'residual_routing': loss_residual_routing.item(),
                    'semantic_margin': loss_semantic_margin.item(),
                    'semantic_preservation': loss_semantic_preservation.item(),
                    'adv_teacher_anchor': loss_adv_teacher_anchor.item(),
                    'raw_delta_linf_over_255': (
                        raw_delta.detach().abs().flatten(1).amax(1).mean()
                        * 255.0
                    ).item() if not args.VPbaseline else 0.0,
                    'semantic_delta_linf_over_255': (
                        delta.detach().abs().flatten(1).amax(1).mean()
                        * 255.0
                    ).item() if not args.VPbaseline else 0.0,
                }
                rsd_line = '[RSD_DIAG] ' + json.dumps(
                    rsd_record, sort_keys=True
                )
                print(rsd_line, flush=True)
                logger.info(rsd_line)
            if args.debug:
                break
        if args.max_train_batches > 0 and (i + 1) >= args.max_train_batches:
            print(
                f"Stopping epoch after {args.max_train_batches} batches "
                "for the requested short run.",
                flush=True,
            )
            break
    save_checkpoint({
        'epoch': epoch + 1,
        'state_dict': prompter.state_dict(),
        'add_prompter': add_prompter.state_dict(),
        'best_acc1': best_acc1,
        'optimizer': optimizer.state_dict(),
        'vision_encoder_state_dict':model.visual.state_dict(),
        'separator_state_dict': rsd.state_dict() if rsd is not None else {},
        'patc_state_dict': patc.state_dict() if patc is not None else {},
        'training_args': vars(args),
        'checkpoint_format': 'pard_clip_ft_v2',
        }, args)
    return losses.avg, top1.avg


def validate(val_loader_list, val_dataset_name, texts_list, model,frozen_model,optimizer, device,
                prompter, add_prompter, args):
    dataset_num = len(val_loader_list)
    acc_all = []

    test_stepsize = args.test_stepsize

    for cnt in range(dataset_num):

        val_loader = val_loader_list[cnt]
        texts = texts_list[cnt]
        dataset_name = val_dataset_name[cnt]

        batch_time = AverageMeter('Time', ':6.3f')
        losses = AverageMeter('Loss', ':.4e')
        top1_org = AverageMeter('Original Acc@1', ':6.2f')
        top1_adv_org = AverageMeter('Adv Original Acc@1', ':6.2f')

        progress = ProgressMeter(
            len(val_loader),
            [batch_time, losses, top1_org, top1_adv_org],
            prefix=dataset_name + '_Validate: ')

        # switch to evaluation mode
        prompter.eval()
        add_prompter.eval()
        model.eval()
        model.zero_grad()
        frozen_model.eval()

        end = time.time()
        for i, (images, target) in enumerate(tqdm(val_loader)):
            images = images.to(device)
            target = target.to(device)
            text_tokens = clip.tokenize(texts).to(device)
            ground_truth = torch.arange(len(target), dtype=torch.long, device=device)
            with autocast():

                # compute output
                with torch.no_grad():
                    """clean images"""
                    prompt_token = None
                    output_org = multiGPU_CLIP(model, clip_img_preprocessing(images,device), text_tokens, target, device, None)[0]

                    acc1 = accuracy(output_org, target, topk=(1,))
                    top1_org.update(acc1[0].item(), images.size(0))
                    
                """adv images"""
                delta_noprompt = attack_pgd(None, model, None, images, target, text_tokens,
                                            test_stepsize, args.test_numsteps, 'l_inf', device, args, epsilon=args.test_eps)
                attacked_images = images + delta_noprompt
                with torch.no_grad():
                    output_org_adv, logits_text, _= multiGPU_CLIP(model, clip_img_preprocessing(attacked_images,device),
                                                        text_tokens, target, device, None)

                    CrossEntropyLoss = torch.nn.CrossEntropyLoss().to(device)
                    loss_img = CrossEntropyLoss(output_org_adv[:,target], ground_truth)
                    loss_txt = CrossEntropyLoss(logits_text[target,:], ground_truth)
                    loss = (loss_img + loss_txt)/2
                    losses.update(loss.item(), images.size(0))
                    
                    acc1 = accuracy(output_org_adv, target, topk=(1,))
                    top1_adv_org.update(acc1[0].item(), images.size(0))
                
            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq == 0:
                entries = progress.display(i)
                logger.info(entries)
                if args.debug:
                    break

        print(dataset_name + ' * Adv Original Acc@1 {top1_adv_org.avg:.3f}' '* Original Acc@1 {top1_org.avg:.3f}'
              .format(top1_adv_org=top1_adv_org, top1_org=top1_org))
        logger.info(dataset_name + ' * Adv Original Acc@1 {top1_adv_org.avg:.3f} ' '* Original Acc@1 {top1_org.avg:.3f}'
              .format(top1_adv_org=top1_adv_org, top1_org=top1_org))
        
        acc_all.append(top1_adv_org.avg)
    return np.mean(acc_all)

if __name__ == '__main__':
    main()
