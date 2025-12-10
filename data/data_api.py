import os
import sys
import inspect
currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)

from utils.utils import str2list
# Ensure all necessary DataModules are imported
from data.custom_imagenet_data import custom_ImagenetDataModule, LeafClassificationDataModule, LeafRegressionDataModule, MultiModalDataModule
from data.custom_imagenet_data import build_imagenet_transform


__all__ = ['LitDataModule']


def LitDataModule(hparams):
    dm =None
    CLASS_NAMES = None
    # drop_last for training can be specific to datamodule or a hparam
    # For regression, usually False unless dataset size is not multiple of batch size and it matters
    drop_last_train = getattr(hparams, 'drop_last_train', False)
    bs = hparams.batch_size
    bs_eva = getattr(hparams, 'batch_size_eva', hparams.batch_size) # Use batch_size if bs_eva not present
    n_gpus = 1 # Default to 1
    if hasattr(hparams, 'gpus') and hparams.gpus is not None:
        try:
            parsed_gpus = str2list(str(hparams.gpus))
            if isinstance(parsed_gpus, list):
                n_gpus = len(parsed_gpus)
            elif isinstance(parsed_gpus, int) and parsed_gpus > 0: # str2list can return int if input is like "1"
                n_gpus = parsed_gpus
            # Check if hparams.gpus was already an int (e.g. if PTL sets it directly in hparams)
            elif isinstance(hparams.gpus, int) and hparams.gpus > 0 :
                 n_gpus = hparams.gpus
        except Exception as e:
            print(f"Warning: Could not parse hparams.gpus ('{hparams.gpus}'). Defaulting n_gpus to 1. Error: {e}")
            n_gpus = 1 # Fallback on parsing error
    n_gpus = max(1, n_gpus) # Ensure n_gpus is at least 1

    n_nodes = getattr(hparams, 'num_nodes', 1) # Default to 1 if not present
    current_strategy = getattr(hparams, 'strategy', None) # Safely get strategy, defaults to None if not found

    # The batch_size and batch_size_eva passed to the DataModule constructor
    # should be the global ones for hparam logging consistency.
    # PTL Trainer + DDP strategy will handle effective batch size per GPU.
    # So, we use 'bs' and 'bs_eva' directly from hparams, not the calculated ones.
    # The calculated ones (local variables 'batch_size', 'batch_size_eva') are not needed here anymore.

    if hparams.dataset_name == "imagenet":
        dm = custom_ImagenetDataModule(
            image_size=hparams.image_size,
            data_dir=hparams.data_dir,
            train_transforms=build_imagenet_transform(is_train=True, args=hparams, image_size=hparams.image_size),
            train_transforms_multi_scale=None if hparams.multi_scale is None else build_imagenet_transform(
                is_train=True, args=hparams, image_size=int(hparams.multi_scale.split('_')[0])),
            scaling_epoch=None if hparams.multi_scale is None else int(hparams.multi_scale.split('_')[1]),
            val_transforms=build_imagenet_transform(is_train=False, args=hparams, image_size=hparams.image_size),
            num_workers=hparams.num_workers,
            pin_memory=hparams.pin_memory,
            batch_size=bs, # Pass global batch_size
            batch_size_eva=bs_eva, # Pass global batch_size_eva
            drop_last=drop_last_train
        )
    elif hparams.dataset_name == "leaf_date_classification": # Condition for leaf date classification task
        csv_path = getattr(hparams, 'csv_path', None)
        img_dir = getattr(hparams, 'img_dir', None)
        if csv_path is None or img_dir is None:
            raise ValueError("For 'leaf_date_classification' dataset, 'csv_path' and 'img_dir' must be specified in hparams.")

        dm = LeafClassificationDataModule(
            hparams_view=hparams,
            csv_path=csv_path,
            img_dir=img_dir,
            image_path_column=getattr(hparams, 'image_path_column', 'image_path'),
            class_label_column=getattr(hparams, 'class_label_column', '样品日期'), # Ensure this matches your CSV
            batch_size=bs, # Pass global batch_size from hparams
            batch_size_eva=bs_eva, # Pass global batch_size_eva from hparams
            num_workers=hparams.num_workers,
            pin_memory=getattr(hparams, 'pin_memory', True),
            train_frac=getattr(hparams, 'train_frac', 0.8),
            val_frac=getattr(hparams, 'val_frac', 0.1),
            random_state=getattr(hparams, 'random_state', 42),
            drop_last_train=getattr(hparams, 'drop_last_train', True) # Default True for classification DDP
        )
        # CLASS_NAMES could potentially be populated from dm.class_to_idx.keys() if needed elsewhere
    elif hparams.dataset_name == "leaf_regression": # Condition for the regression task
        csv_path = getattr(hparams, 'csv_path', None)
        img_dir = getattr(hparams, 'img_dir', None)
        if csv_path is None or img_dir is None:
            raise ValueError("For 'leaf_regression' dataset, 'csv_path' and 'img_dir' must be specified in hparams.")

        dm = LeafRegressionDataModule(
            hparams_view=hparams,
            csv_path=csv_path,
            img_dir=img_dir,
            image_path_column=getattr(hparams, 'image_path_column', 'image_path'),
            label_column=getattr(hparams, 'regression_label_column', '萝卜硫苷含量ISO(umol/g干重)'), # Use a specific hparam for regression label column
            batch_size=bs,
            batch_size_eva=bs_eva,
            num_workers=hparams.num_workers,
            pin_memory=getattr(hparams, 'pin_memory', True),
            train_frac=getattr(hparams, 'train_frac', 0.8),
            val_frac=getattr(hparams, 'val_frac', 0.1),
            random_state=getattr(hparams, 'random_state', 42),
            drop_last_train=getattr(hparams, 'drop_last_train_regression', False) # Default False for regression
        )
        # CLASS_NAMES is not applicable for regression
    elif hparams.dataset_name == "multimodal_fusion":
        dm = MultiModalDataModule(
            hparams_view=hparams,
            # Correctly pass the two separate CSV paths from hparams
            image_label_csv_path=hparams.image_label_csv_path,
            text_features_csv_path=hparams.text_features_csv_path,
            img_dir=hparams.img_dir,
            image_path_column=hparams.image_path_column,
            text_feature_columns=hparams.text_feature_columns,
            label_column=hparams.label_column,
            batch_size=bs,
            num_workers=hparams.num_workers,
            pin_memory=getattr(hparams, 'pin_memory', True)
        )
    else:
        print(f"Invalid dataset_name '{hparams.dataset_name}', exiting...")
        exit()

    return dm, CLASS_NAMES