import os
import sys
import inspect
currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)

from torch.optim.lr_scheduler import *
from models import *
from utils.utils import *
import torch
import pytorch_lightning as pl

from timm.data import Mixup
from timm.models import create_model
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from timm.scheduler import create_scheduler
from timm.optim import create_optimizer
from timm.utils import accuracy # Will be removed for regression metrics
from pl_bolts.optimizers.lr_scheduler import LinearWarmupCosineAnnealingLR
from utils.loss import DistillationLoss
# For potential regression metrics later, if needed beyond MSE
# from torchmetrics import MeanSquaredError, MeanAbsoluteError, R2Score


def build_criterion(args, task_type='classification'): # Added task_type
    if task_type == 'regression':
        return torch.nn.MSELoss()
    # Original classification logic
    if args.mixup > 0.:
        # smoothing is handled with mixup label transform
        criterion = SoftTargetCrossEntropy()
    elif args.smoothing:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()
    return criterion


def build_mixup_fn(args, num_classes, task_type='classification'): # Added task_type
    if task_type == 'regression': # Mixup might not be directly applicable or need adjustment for regression
        if args.mixup > 0 or args.cutmix > 0:
            print("Warning: Mixup/Cutmix is enabled but may not be suitable for regression tasks without adaptation.")
        return None # Disable mixup for regression by default for now
    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    if mixup_active:
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=num_classes)
    return mixup_fn


class LitModel(pl.LightningModule):
    def __init__(self, num_classes, hparams):
        super().__init__()

        # Robustly handle hparams whether it's a dict or a Namespace
        if isinstance(hparams, dict):
            hparams = Namespace(**hparams)

        self.save_hyperparameters(hparams)
        if 'fasternet' in hparams.model_name:
            # Prepare a dictionary of arguments for the FasterNet model
            model_kwargs = {
                'mlp_ratio': hparams.mlp_ratio,
                'embed_dim': hparams.embed_dim,
                'depths': hparams.depths,
                'pretrained': hparams.pretrained,
                'feature_dim': hparams.feature_dim,
                'patch_size': hparams.patch_size,
                'patch_stride': hparams.patch_stride,
                'patch_size2': hparams.patch_size2,
                'patch_stride2': hparams.patch_stride2,
                'num_classes': num_classes,
                'layer_scale_init_value': hparams.layer_scale_init_value,
                'drop_path_rate': hparams.drop_path_rate,
                'norm_layer': hparams.norm_layer,
                'act_layer': hparams.act_layer,
                # --- Parameters for the New Parallel Architecture ---
                'pconv_n_div': getattr(hparams, 'pconv_n_div', 4),
                'pconv_fw_type': getattr(hparams, 'pconv_fw_type', 'split_cat'),
                'use_parallel_bra_stages': getattr(hparams, 'use_parallel_bra_stages', []),
                'bra_fusion_weight': getattr(hparams, 'bra_fusion_weight', 0.5),
                'bra_config': getattr(hparams, 'bra_config', None),
            }

            self.model = create_model(
                hparams.model_name,
                **model_kwargs
            )
        else:
            self.model = create_model(
                hparams.model_name,
                pretrained=hparams.pretrained,
                num_classes=num_classes
            )

        base_criterion = build_criterion(hparams)
        self.distillation_type = hparams.distillation_type
        if hparams.distillation_type == 'none':
            self.criterion = base_criterion
        else:
            # assert hparams.teacher_path, 'need to specify teacher-path when using distillation'
            # Distillation is unlikely to be used directly for regression fine-tuning without adaptation
            if hparams.distillation_type != 'none':
                print("Warning: Distillation is enabled but might not be suitable for regression fine-tuning without adaptation.")
            # Fallback to base_criterion if distillation not suitable for regression
            self.criterion = base_criterion


        # For regression, train and eval criterion are the same (MSE)
        # And num_classes passed to LitModel constructor should be 1 for regression
        self.task_type = 'regression' if num_classes == 1 else 'classification'
        
        if self.task_type == 'regression':
            self.criterion = torch.nn.MSELoss()
            self.criterion_eva = torch.nn.MSELoss()
            # Initialize metrics for regression if torchmetrics is available and desired
            # self.train_mse = MeanSquaredError()
            # self.val_mse = MeanSquaredError()
            # self.test_mse = MeanSquaredError()
            # self.val_r2 = R2Score()
            # self.test_r2 = R2Score()
        else: # Classification
            self.criterion = build_criterion(hparams, task_type='classification')
            self.criterion_eva = torch.nn.CrossEntropyLoss()
            # Potentially re-enable distillation logic here if needed for classification fine-tuning

        self.mixup_fn = build_mixup_fn(hparams, num_classes, task_type=self.task_type)

    def forward(self, x):
        return self.model(x)

    def on_train_epoch_start(self):
        if self.hparams.multi_scale is not None:
            if self.current_epoch == int(self.hparams.multi_scale.split('_')[1]):
                # image_size = self.hparams.image_size
                self.trainer.reset_train_dataloader(self)

    def _calculate_loss(self, batch, mode="train"):
        imgs, labels = batch
        # Ensure labels are correctly shaped for regression loss [B, 1]
        if self.task_type == 'regression' and labels.ndim == 1:
            labels = labels.unsqueeze(1)

        if mode == "train" and self.mixup_fn is not None and self.task_type == 'classification': # Mixup for classification
            imgs, labels = self.mixup_fn(imgs, labels)
        
        preds = self.model(imgs) # preds should be [B, 1] for regression

        if self.task_type == 'regression':
            loss = self.criterion(preds, labels) # MSELoss
            self.log(f"{mode}_mse_loss", loss, prog_bar=True, sync_dist=True if torch.cuda.device_count() > 1 else False)
            # Optionally log other metrics like R2 if implemented
            # if mode != "train":
            #     # Example with torchmetrics (if you decide to use it)
            #     # self.val_r2.update(preds, labels)
            #     # self.log(f"{mode}_r2_score", self.val_r2, on_step=False, on_epoch=True, prog_bar=True)
            #     pass

        else: # Classification
            if mode == "train":
                if self.distillation_type == 'none':
                    loss = self.criterion(preds, labels)
                else: # Assuming distillation criterion handles (imgs, preds, labels)
                    loss = self.criterion(imgs, preds, labels)
            else: # val/test for classification
                loss = self.criterion_eva(preds, labels)
            
            self.log("%s_loss" % mode, loss, sync_dist=True if torch.cuda.device_count() > 1 else False)
            if mode != "train":
                acc1, acc5 = accuracy(preds, labels, topk=(1, 5))
                self.log("%s_acc1" % mode, acc1, prog_bar=True, sync_dist=True if torch.cuda.device_count() > 1 else False)
                self.log("%s_acc5" % mode, acc5, sync_dist=True if torch.cuda.device_count() > 1 else False)
        return loss

    def training_step(self, batch, batch_idx):
        loss = self._calculate_loss(batch, mode="train")
        return loss

    def validation_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode="val")

    def test_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode="test")

    def configure_optimizers(self):
        # Set up differential learning rates
        # New layers (BiFormer attention blocks) might use hparams.lr (or a specific hparams.lr_new_layers)
        # Pretrained backbone layers use a smaller LR (e.g., hparams.lr_backbone or hparams.lr * 0.1)
        
        lr_new_layers = getattr(self.hparams, 'lr_new_layers', self.hparams.lr) # Default to main LR if not specified
        lr_backbone = getattr(self.hparams, 'lr_backbone', self.hparams.lr * 0.1) # Default to 1/10th of main LR

        new_layer_params = []
        backbone_params = []
        
        # Assuming BiFormer blocks are within 'stages.X.blocks.Y.spatial_mixing'
        # and the final head 'model.head' if it's being trained from scratch for regression
        # For fine-tuning a backbone for feature extraction, the head might not be the primary focus initially,
        # or it's a new regression head.
        
        # Identify parameters of the new BiFormer attention layers and the model's head
        # The head of self.model (which is FasterNet instance) is self.model.head
        # The BiFormer attention layers are named 'spatial_mixing' within each MLPBlock
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if 'spatial_mixing' in name:
                new_layer_params.append(param)
            elif 'head' in name: # Assuming self.model.head is the final layer for regression (num_classes=1)
                new_layer_params.append(param) # Train the new head with higher LR
            else:
                backbone_params.append(param)

        param_groups = [
            {'params': backbone_params, 'lr': lr_backbone, 'name': 'backbone'},
            {'params': new_layer_params, 'lr': lr_new_layers, 'name': 'new_layers'}
        ]
        
        # Print parameter group info for verification
        print(f"Optimizer: Backbone params ({len(backbone_params)}) with LR {lr_backbone}")
        print(f"Optimizer: New layer params ({len(new_layer_params)}) with LR {lr_new_layers}")

        # create_optimizer might need to be adapted or we directly instantiate AdamW
        # For simplicity, let's assume create_optimizer can handle param_groups if hparams.optimizer_name is AdamW
        # Or, we can directly instantiate AdamW if create_optimizer doesn't support groups well.
        # Let's try to make create_optimizer work by passing only relevant hparams for it.
        
        # Simplified hparams for create_optimizer, as it might not expect param_groups directly
        optimizer_hparams = Namespace(
            opt=getattr(self.hparams, 'opt', 'adamw'),
            weight_decay=getattr(self.hparams, 'weight_decay', 0.05),
            momentum=getattr(self.hparams, 'momentum', 0.9), # For SGD
            opt_eps=getattr(self.hparams, 'opt_eps', 1e-8), # For AdamW
            opt_betas=getattr(self.hparams, 'opt_betas', None) # For AdamW
            # lr is set per group, so not needed here for create_optimizer if it takes groups
        )

        # If create_optimizer from timm is used, it typically doesn't take param_groups directly in its main signature.
        # It's usually: optimizer = create_optimizer(args, model)
        # So, we might need to instantiate AdamW directly.
        if optimizer_hparams.opt.lower() == 'adamw':
            optimizer = torch.optim.AdamW(param_groups,
                                          eps=optimizer_hparams.opt_eps,
                                          betas=optimizer_hparams.opt_betas if optimizer_hparams.opt_betas else (0.9, 0.999),
                                          weight_decay=optimizer_hparams.weight_decay)
        elif optimizer_hparams.opt.lower() == 'sgd':
            optimizer = torch.optim.SGD(param_groups,
                                        momentum=optimizer_hparams.momentum,
                                        weight_decay=optimizer_hparams.weight_decay)
        else:
            # Fallback or raise error if another optimizer is specified and not handled here
            print(f"Warning: Optimizer {optimizer_hparams.opt} not explicitly handled for param_groups, attempting default create_optimizer.")
            optimizer = create_optimizer(self.hparams, param_groups)


        if self.hparams.sched == 'cosine':
            scheduler = LinearWarmupCosineAnnealingLR(optimizer,
                            warmup_epochs=self.hparams.warmup_epochs,
                            max_epochs=self.hparams.epochs,
                            warmup_start_lr=self.hparams.warmup_lr,
                            eta_min=self.hparams.min_lr
                        )
        else:
            # scheduler, _ = create_scheduler(self.hparams, optimizer)
            raise NotImplementedError

        return [optimizer], [scheduler]



# ---- Added for End-to-End Multi-Modal Fusion Task ----
from .fasternet import EndToEndMultiModalNet

class MultiModalLitModel(pl.LightningModule):
    # Add backbone_hparams as an optional argument
    def __init__(self, hparams, backbone_hparams=None):
        super().__init__()
        # Use Namespace for consistent access
        if isinstance(hparams, dict):
            hparams = Namespace(**hparams)
        self.save_hyperparameters(hparams)

        # 1. Load the pre-trained image backbone
        print("Loading pre-trained image backbone...")
        ckpt_path = self.hparams.image_checkpoint_path

        if ckpt_path.endswith(".pth"):
            print(f"--- Detected .pth file: '{ckpt_path}'. Loading with provided backbone hparams. ---")
            if backbone_hparams is None:
                raise ValueError("backbone_hparams must be provided when loading a .pth file.")
            
            # Create the LitModel instance using the correct, complete hparams for the backbone
            image_backbone_lit_model = LitModel(num_classes=1, hparams=backbone_hparams)
            
            # Load the state dict
            state_dict = torch.load(ckpt_path, map_location='cpu')
            if 'model' in state_dict:
                state_dict = state_dict['model']
            
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

            # --- FIX for size mismatch: Remove the pre-trained head before loading ---
            # The pre-trained model was for 1000 classes, our regression model is for 1 class.
            if 'head.weight' in state_dict:
                print("Removing pre-trained 'head.weight' due to class mismatch.")
                del state_dict['head.weight']
            if 'head.bias' in state_dict:
                print("Removing pre-trained 'head.bias' due to class mismatch.")
                del state_dict['head.bias']

            # Load weights and handle mismatches (e.g., the final classification head)
            missing_keys, unexpected_keys = image_backbone_lit_model.model.load_state_dict(state_dict, strict=False)
            print(f"Loaded weights with {len(missing_keys)} missing keys and {len(unexpected_keys)} unexpected keys.")
            if unexpected_keys:
                 print(f"Unexpected keys: {unexpected_keys}")

        else: # Assuming .ckpt file, which contains its own hparams
            print(f"--- Detected .ckpt file: '{ckpt_path}'. Loading PTL checkpoint. ---")
            image_backbone_lit_model = LitModel.load_from_checkpoint(
                checkpoint_path=ckpt_path,
                map_location='cpu',
                num_classes=1 # Override num_classes for our regression task
            )

        image_backbone = image_backbone_lit_model.model
        print("Image backbone loaded successfully.")

        # 2. Instantiate the main multi-modal model
        # The image_feature_dim should be robustly determined from the loaded backbone
        try:
            # Try to get feature_dim from the loaded model's hparams if they exist
            img_feature_dim = image_backbone_lit_model.hparams.feature_dim
        except AttributeError:
            # Fallback for .pth-loaded models that don't have PTL-managed hparams
            img_feature_dim = backbone_hparams.feature_dim if backbone_hparams else 1280
            print(f"Warning: Could not find 'feature_dim' in LitModel hparams. Falling back to value: {img_feature_dim}")


        self.model = EndToEndMultiModalNet(
            image_backbone=image_backbone,
            text_feature_dim=self.hparams.text_feature_dim,
            image_feature_dim=img_feature_dim,
            text_hidden_dim=self.hparams.text_hidden_dim,
            fusion_mode=getattr(self.hparams, 'fusion_mode', 'cross_attention'),
            fusion_nhead=self.hparams.fusion_nhead,
            fusion_hidden_dim=self.hparams.fusion_hidden_dim,
            dropout_rate=self.hparams.dropout_rate
        )
        
        # 3. Define loss
        self.criterion = torch.nn.MSELoss()
        
        # Add lists to store loss history for plotting
        self.train_loss_history = []
        self.val_loss_history = []
        
        # --- Add R2 Score metric and history lists ---
        # This was missing the self.val_r2 initialization
        from torchmetrics import R2Score
        self.train_r2 = R2Score()
        self.val_r2 = R2Score()
        self.train_r2_history = []
        self.val_r2_history = []

    def forward(self, image, text):
        return self.model(image, text)

    def _calculate_loss(self, batch, mode="train"):
        images, text_features, labels = batch
        
        preds = self(images, text_features)
        loss = self.criterion(preds, labels.squeeze()) # Ensure labels are [B]

        self.log(f"{mode}_mse_loss", loss, prog_bar=True, sync_dist=True if torch.cuda.device_count() > 1 else False)
        
        # --- Calculate, log, and store R2 score ---
        if mode == "train":
            r2 = self.train_r2(preds, labels.squeeze())
        else: # val or test
            r2 = self.val_r2(preds, labels.squeeze())
        
        self.log(f"{mode}_r2", r2, prog_bar=True, sync_dist=True if torch.cuda.device_count() > 1 else False)
        
        return loss, r2 # Return both for history tracking

    def training_step(self, batch, batch_idx):
        loss, r2 = self._calculate_loss(batch, "train")
        self.train_loss_history.append(loss)
        self.train_r2_history.append(r2)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, r2 = self._calculate_loss(batch, "val")
        self.val_loss_history.append(loss)
        self.val_r2_history.append(r2)
        return loss

    def test_step(self, batch, batch_idx):
        self._calculate_loss(batch, "test")

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        # Manually unpack the batch and call forward
        images, text_features, labels = batch
        preds = self(images, text_features)
        # Return both predictions and labels to ensure they are synced
        return preds, labels

    def configure_optimizers(self):
        # --- Gradual Unfreezing / Differential Learning Rate Setup ---
        
        # Get learning rates from hparams, with defaults
        lr_new_heads = getattr(self.hparams, 'lr', 1e-4)
        lr_finetune = getattr(self.hparams, 'lr_finetune', 1e-6) # LR for the last stage of the backbone

        # Create parameter groups
        new_heads_params = []
        finetune_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue # Skip frozen layers
            
            if 'image_backbone.stages.3' in name:
                finetune_params.append(param)
            elif 'text_branch' in name or 'fusion_layer' in name or 'regression_head' in name:
                new_heads_params.append(param)
            else:
                # This case should ideally not be hit if freezing logic is correct,
                # but as a safeguard, we add other trainable params to the finetune group.
                print(f"Warning: Unexpected trainable parameter placed in fine-tuning group: {name}")
                finetune_params.append(param)

        param_groups = [
            {'params': finetune_params, 'lr': lr_finetune, 'name': 'finetune_layers'},
            {'params': new_heads_params, 'lr': lr_new_heads, 'name': 'new_heads'}
        ]
        
        print(f"Optimizer: New Heads params ({len(new_heads_params)}) with LR {lr_new_heads}")
        print(f"Optimizer: Fine-tuning params ({len(finetune_params)}) with LR {lr_finetune}")

        optimizer = torch.optim.AdamW(
            param_groups,
            # lr is set per group, so the top-level lr is not used by AdamW when groups are provided
            weight_decay=getattr(self.hparams, 'weight_decay', 0.01)
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            'min', 
            patience=getattr(self.hparams, 'scheduler_patience', 10),
            factor=0.1
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_mse_loss",
            },
        }
