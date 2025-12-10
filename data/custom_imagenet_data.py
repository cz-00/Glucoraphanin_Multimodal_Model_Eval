# type: ignore[override]
import os
from typing import Any, Callable, Optional

import torch
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
from torchvision import datasets
from utils.utils import *

from pl_bolts.datasets import UnlabeledImagenet
from pl_bolts.transforms.dataset_normalizations import imagenet_normalization
from pl_bolts.utils import _TORCHVISION_AVAILABLE
from pl_bolts.utils.warnings import warn_missing_pkg

from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data import create_transform

if _TORCHVISION_AVAILABLE:
    from torchvision import transforms
else:  # pragma: no cover
    warn_missing_pkg("torchvision")


class custom_ImagenetDataModule(LightningDataModule):
    """
    The train set is the imagenet train.
    The val/test set are the official imagenet validation set.

    """

    name = "imagenet"

    def __init__(
        self,
        data_dir: str,
        meta_dir: Optional[str] = None,
        image_size: int = 224,
        num_workers: int = 0,
        batch_size: int = 32,
        batch_size_eva: int = 32,
        # dist_eval: bool = True,
        pin_memory: bool = True,
        drop_last: bool = False,
        train_transforms_multi_scale = None,
        scaling_epoch = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """
        Args:
            data_dir: path to the imagenet dataset file
            meta_dir: path to meta.bin file
            image_size: final image size
            num_workers: how many data workers
            batch_size: batch_size
            pin_memory: If true, the data loader will copy Tensors into CUDA pinned memory before
                        returning them
            drop_last: If true drops the last incomplete batch
        """
        super().__init__(*args, **kwargs)

        if not _TORCHVISION_AVAILABLE:  # pragma: no cover
            raise ModuleNotFoundError(
                "You want to use ImageNet dataset loaded from `torchvision` which is not installed yet."
            )

        self.image_size = image_size
        self.dims = (3, self.image_size, self.image_size)
        self.data_dir = data_dir
        self.num_workers = num_workers
        self.meta_dir = meta_dir
        self.batch_size = batch_size
        self.batch_size_eva = batch_size_eva
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.num_samples = 1281167
        self.num_tasks = get_world_size()
        self.global_rank = get_rank()
        self.train_transforms_multi_scale = train_transforms_multi_scale
        self.scaling_epoch = scaling_epoch
        # self.dist_eval = dist_eval

    @property
    def num_classes(self) -> int:
        return 1000

    def _verify_splits(self, data_dir: str, split: str) -> None:
        dirs = os.listdir(data_dir)

        if split not in dirs:
            raise FileNotFoundError(
                f"a {split} Imagenet split was not found in {data_dir},"
                f" make sure the folder contains a subfolder named {split}"
            )

    def prepare_data(self) -> None:
        """This method already assumes you have imagenet2012 downloaded. It validates the data using the meta.bin.

        .. warning:: Please download imagenet on your own first.
        To get imagenet:
        1. download yourself from http://www.image-net.org/challenges/LSVRC/2012/downloads
        2. download the devkit (ILSVRC2012_devkit_t12.tar.gz)
        """
        self._verify_splits(self.data_dir, "train")
        self._verify_splits(self.data_dir, "val")

    def setup(self, stage: Optional[str] = None) -> None:
        """Creates train, val, and test dataset."""
        if stage == "fit" or stage is None:
            train_transforms = self.train_transform() if self.train_transforms is None else self.train_transforms
            val_transforms = self.val_transform() if self.val_transforms is None else self.val_transforms

            self.dataset_train = datasets.ImageFolder(os.path.join(self.data_dir, 'train'), transform=train_transforms)
            self.dataset_val = datasets.ImageFolder(os.path.join(self.data_dir, 'val'), transform=val_transforms)

            if self.train_transforms_multi_scale is not None:
                self.dataset_train_multi_scale = datasets.ImageFolder(os.path.join(self.data_dir, 'train'),
                                                          transform=self.train_transforms_multi_scale)
            else:
                self.dataset_train_multi_scale = None

        if stage == "test" or stage is None:
            val_transforms = self.val_transform() if self.val_transforms is None else self.val_transforms
            self.dataset_test = datasets.ImageFolder(os.path.join(self.data_dir, 'val'), transform=val_transforms)

    def train_dataloader(self) -> DataLoader:
        if self.dataset_train_multi_scale is not None and \
                self.trainer.current_epoch < self.scaling_epoch:
            dataset = self.dataset_train_multi_scale
            print("load dataset_train_multi_scale")
        else:
            dataset = self.dataset_train
            print("load dataset_train")

        loader: DataLoader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            drop_last=self.drop_last,
            pin_memory=self.pin_memory
        )
        return loader

    def val_dataloader(self) -> DataLoader:
        loader: DataLoader = DataLoader(
            self.dataset_val,
            batch_size=self.batch_size_eva,
            # persistent_workers=True,
            shuffle=False,
            num_workers=self.num_workers,
            drop_last=False,
            pin_memory=self.pin_memory
        )
        return loader

    def test_dataloader(self) -> DataLoader:
        """Uses the validation split of imagenet2012 for testing."""
        loader: DataLoader = DataLoader(
            self.dataset_test,
            batch_size=self.batch_size_eva,
            # persistent_workers=True,
            shuffle=False,
            num_workers=self.num_workers,
            drop_last=False,
            pin_memory=self.pin_memory
        )
        return loader

    def train_transform(self) -> Callable:
        preprocessing = transforms.Compose(
            [
                transforms.RandomResizedCrop(self.image_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                imagenet_normalization(),
            ]
        )

        return preprocessing

    def val_transform(self) -> Callable:

        preprocessing = transforms.Compose(
            [
                transforms.Resize(self.image_size + 32),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                imagenet_normalization(),
            ]
        )
        return preprocessing


def build_imagenet_transform(is_train, args, image_size):
    resize_im = image_size > 32
    if is_train:
        # this should always dispatch to transforms_imagenet_train
        transform = create_transform(
            input_size=image_size,
            is_training=True,
            # use_prefetcher=args.use_prefetcher,
            color_jitter=args.color_jitter,
            auto_augment=args.aa,
            interpolation=args.train_interpolation,
            re_prob=args.reprob,
            re_mode=args.remode,
            re_count=args.recount,
        )
        if not resize_im:
            # replace RandomResizedCropAndInterpolation with
            # RandomCrop
            transform.transforms[0] = transforms.RandomCrop(
                image_size, padding=4)
        return transform

    t = []
    if resize_im:
        # warping (no cropping) when evaluated at 384 or larger
        if image_size >= 384:
            t.append(
                transforms.Resize((image_size, image_size),
                                  interpolation=transforms.InterpolationMode.BICUBIC),
            )
            print(f"Warping {image_size} size input images...")
        else:
            # size = int((256 / 224) * image_size)
            size = int(1.0*image_size/args.test_crop_ratio)
            t.append(
                transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),  # to maintain same ratio w.r.t. 224 images
            )
            t.append(transforms.CenterCrop(image_size))

    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
    return transforms.Compose(t)

# Added for regression task
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset # Keep PyTorch's Dataset
# Alias DataLoader to avoid conflict with PTL's internal DataLoader if any, though PTL uses torch.utils.data.DataLoader
from torch.utils.data import DataLoader as TorchDataLoader
from sklearn.model_selection import train_test_split
# Ensure pytorch_lightning is imported if not already at the top, it is as pl
# import pytorch_lightning as pl # Already imported as pl at line 6

class LeafRegressionDataset(Dataset): # Renamed for regression
    def __init__(self, dataframe: pd.DataFrame, img_dir: str, transform: Optional[Callable] = None,
                 image_path_column: str = 'image_path',
                 label_column: str = '萝卜硫苷含量ISO(umol/g干重)'): # Target specific label column
        """
        Args:
            dataframe (pd.DataFrame): DataFrame containing image filenames and labels.
            img_dir (str): Directory with all images.
            transform (callable, optional): Optional transform to be applied on a sample.
            image_path_column (str): Name of the column in dataframe that contains the image filenames.
            label_column (str): Name of the column in dataframe that contains the labels.
        """
        self.dataframe = dataframe.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        self.image_path_column = image_path_column
        self.label_column = label_column # Changed from class_label_column
        # class_to_idx is not needed for regression

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_filename = self.dataframe.iloc[idx][self.image_path_column]
        # Construct full image path using img_dir and the filename from CSV
        img_path = os.path.join(self.img_dir, img_filename)
        
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            print(f"FATAL: Image file not found {img_path}. Please check csv_path and img_dir in your config.")
            raise
        except Exception as e:
            print(f"Warning: Error loading image {img_path}: {e}. Returning None,None.")
            return None, None # Needs to be handled by collate_fn

        label_value = self.dataframe.iloc[idx][self.label_column]
        label = torch.tensor(float(label_value), dtype=torch.float32).unsqueeze(0) # Float for regression, ensure shape [1]

        if self.transform:
            image = self.transform(image)
        
        # Ensure image is a tensor if transform doesn't include ToTensor (build_imagenet_transform does)
        # if not isinstance(image, torch.Tensor) and _TORCHVISION_AVAILABLE:
        #     image = transforms.ToTensor()(image)

        return image, label

def collate_fn_skip_none_classification(batch): # Renamed for clarity
    # Filter out None items, which may result from image loading errors in __getitem__
    # This can happen if an image file is corrupt or missing and __getitem__ returns (None, None)
    filtered_batch = [item for item in batch if item[0] is not None and item[1] is not None]
    if not filtered_batch:
        return None
    return torch.utils.data.dataloader.default_collate(filtered_batch)


class LeafClassificationDataModule(LightningDataModule):
    def __init__(self,
                 hparams_view: object,
                 csv_path: str,
                 img_dir: str,
                 image_path_column: str = 'image_path',
                 class_label_column: str = '样品日期', # Changed for classification
                 batch_size: int = 32,
                 batch_size_eva: int = 32, # Added for consistency, can be same as batch_size
                 num_workers: int = 4,
                 train_frac: float = 0.8,
                 val_frac: float = 0.1,
                 random_state: int = 42,
                 pin_memory: bool = True,
                 drop_last_train: bool = False, # For classification, often True if using DDP
                 **kwargs):
        super().__init__()
        self.save_hyperparameters(ignore=['hparams_view'])
        
        self.hparams_view_ref = hparams_view
        self.csv_path = csv_path
        self.img_dir = img_dir
        self.image_path_column = image_path_column
        self.class_label_column = class_label_column # Changed
        # Access batch_size etc. via self.hparams after save_hyperparameters
        # self.batch_size = batch_size
        # self.batch_size_eva = batch_size_eva
        # self.num_workers = num_workers
        # self.train_frac = train_frac
        # self.val_frac = val_frac
        # self.random_state = random_state
        # self.pin_memory = pin_memory
        # self.drop_last_train = drop_last_train
        
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.class_to_idx = {}
        self._num_classes = 0


    def prepare_data(self):
        if not os.path.exists(self.hparams.csv_path): # Use self.hparams after save_hyperparameters
            raise FileNotFoundError(f"CSV file not found: {self.hparams.csv_path}")
        
        # Determine class mapping and num_classes
        temp_df = pd.read_csv(self.hparams.csv_path)
        if self.class_label_column not in temp_df.columns:
            raise ValueError(f"Class label column '{self.class_label_column}' not found in CSV {self.hparams.csv_path}")
        
        unique_classes = sorted(temp_df[self.class_label_column].astype(str).unique()) # astype(str) to handle various date formats consistently
        self.class_to_idx = {class_name: i for i, class_name in enumerate(unique_classes)}
        self._num_classes = len(unique_classes)
        print(f"Found {self._num_classes} unique classes (dates): {unique_classes}")
        print(f"Class to index mapping: {self.class_to_idx}")


    def setup(self, stage: Optional[str] = None):
        full_df = pd.read_csv(self.hparams.csv_path)
        # Ensure class label column is treated as string for mapping consistency
        full_df[self.hparams.class_label_column] = full_df[self.hparams.class_label_column].astype(str)

        # Optional: Pre-filter for existing images
        # print(f"Initial CSV rows: {len(full_df)}")
        # def check_img_exists(filename):
        #     return os.path.exists(os.path.join(self.hparams.img_dir, filename)) # Use self.hparams.img_dir
        # full_df = full_df[full_df[self.hparams.image_path_column].apply(check_img_exists)] # Use self.hparams.image_path_column
        # print(f"Rows after checking image existence: {len(full_df)}")
        # if len(full_df) == 0:
        #     raise ValueError("No valid image paths found after checking existence. Verify img_dir and CSV content.")

        test_frac = 1.0 - self.hparams.train_frac - self.hparams.val_frac
        if not (self.hparams.train_frac > 0 and self.hparams.val_frac > 0 and test_frac >= -1e-9 and \
                abs(self.hparams.train_frac + self.hparams.val_frac + test_frac - 1.0) < 1e-9):
             raise ValueError(f"Train ({self.hparams.train_frac}), val ({self.hparams.val_frac}), and derived test ({test_frac}) fractions are problematic.")

        # Stratify by the class label column if possible and there are enough samples per class
        stratify_labels = full_df[self.hparams.class_label_column] if self._num_classes > 1 else None

        train_val_df, test_df_split = pd.DataFrame(columns=full_df.columns), pd.DataFrame(columns=full_df.columns) # Initialize
        if test_frac > 1e-9: # If test_frac is meaningfully positive
            try:
                train_val_df, test_df_split = train_test_split(
                    full_df, test_size=test_frac, random_state=self.hparams.random_state, stratify=stratify_labels
                )
            except ValueError as e:
                print(f"Warning: Stratified test split failed ({e}). Falling back to non-stratified split for test set.")
                train_val_df, test_df_split = train_test_split(
                    full_df, test_size=test_frac, random_state=self.hparams.random_state
                )
        else:
            train_val_df = full_df
            # test_df_split remains empty

        if len(train_val_df) > 0 :
            if (self.hparams.train_frac + self.hparams.val_frac) == 0:
                 raise ValueError("train_frac and val_frac sum cannot both be zero if train_val_df is not empty.")
            relative_val_frac = self.hparams.val_frac / (self.hparams.train_frac + self.hparams.val_frac)
            
            if relative_val_frac == 0:
                 train_df_split = train_val_df
                 val_df_split = pd.DataFrame(columns=full_df.columns)
            elif relative_val_frac == 1:
                 train_df_split = pd.DataFrame(columns=full_df.columns)
                 val_df_split = train_val_df
            else:
                stratify_train_val = train_val_df[self.hparams.class_label_column] if self._num_classes > 1 else None
                try:
                    train_df_split, val_df_split = train_test_split(
                        train_val_df, test_size=relative_val_frac, random_state=self.hparams.random_state, stratify=stratify_train_val
                    )
                except ValueError as e:
                    print(f"Warning: Stratified train/val split failed ({e}). Falling back to non-stratified split.")
                    train_df_split, val_df_split = train_test_split(
                        train_val_df, test_size=relative_val_frac, random_state=self.hparams.random_state
                    )
        else:
            train_df_split = pd.DataFrame(columns=full_df.columns)
            val_df_split = pd.DataFrame(columns=full_df.columns)
        
        current_image_size = getattr(self.hparams_view_ref, 'image_size', 224)
        train_transform = build_imagenet_transform(is_train=True, args=self.hparams_view_ref, image_size=current_image_size)
        val_test_transform = build_imagenet_transform(is_train=False, args=self.hparams_view_ref, image_size=current_image_size)

        if stage == "fit" or stage is None:
            self.train_dataset = LeafClassificationDataset(
                train_df_split, self.hparams.img_dir, train_transform,
                self.hparams.image_path_column, self.hparams.class_label_column, self.class_to_idx)
            self.val_dataset = LeafClassificationDataset(
                val_df_split, self.hparams.img_dir, val_test_transform,
                self.hparams.image_path_column, self.hparams.class_label_column, self.class_to_idx)
        if stage == "test" or stage is None or stage == "predict":
            self.test_dataset = LeafClassificationDataset(
                test_df_split, self.hparams.img_dir, val_test_transform,
                self.hparams.image_path_column, self.hparams.class_label_column, self.class_to_idx)
        
        print(f"DataModule setup: Train: {len(train_df_split)}, Val: {len(val_df_split)}, Test: {len(test_df_split)}")
        if self._num_classes < 1 and (len(train_df_split) > 0 or len(val_df_split) > 0 or len(test_df_split) > 0): # Changed to < 1 for safety
             print(f"Warning: Number of unique classes found is {self._num_classes}. Classification may not be meaningful.")


    def train_dataloader(self):
        if not self.train_dataset: self.setup(stage='fit')
        return TorchDataLoader(self.train_dataset, batch_size=self.hparams.batch_size, shuffle=True,
                               num_workers=self.hparams.num_workers, pin_memory=self.hparams.pin_memory,
                               drop_last=self.hparams.drop_last_train, collate_fn=collate_fn_skip_none_classification)

    def val_dataloader(self):
        if not self.val_dataset: self.setup(stage='fit')
        return TorchDataLoader(self.val_dataset, batch_size=self.hparams.batch_size_eva, shuffle=False,
                               num_workers=self.hparams.num_workers, pin_memory=self.hparams.pin_memory,
                               collate_fn=collate_fn_skip_none_classification)

    def test_dataloader(self):
        if not self.test_dataset: self.setup(stage='test')
        return TorchDataLoader(self.test_dataset, batch_size=self.hparams.batch_size_eva, shuffle=False,
                               num_workers=self.hparams.num_workers, pin_memory=self.hparams.pin_memory,
                               collate_fn=collate_fn_skip_none_classification)
    
    def predict_dataloader(self):
        if not self.test_dataset: self.setup(stage='predict')
        return TorchDataLoader(self.test_dataset, batch_size=self.hparams.batch_size_eva, shuffle=False,
                               num_workers=self.hparams.num_workers, pin_memory=self.hparams.pin_memory,
                               collate_fn=collate_fn_skip_none_classification)

    @property
    def num_classes(self) -> int:
        if self._num_classes == 0 and hasattr(self, 'hparams') and self.hparams.csv_path: # Ensure hparams is available
            # This call might be problematic if hparams aren't fully populated yet by PTL
            # print("Warning: num_classes accessed before prepare_data was called by Trainer. Attempting to run prepare_data.")
            self.prepare_data()
        return self._num_classes


# ---- Added for Regression Task ----

class LeafRegressionDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, img_dir: str, transform: Optional[Callable] = None,
                 image_path_column: str = 'image_path',
                 label_column: str = '萝卜硫苷含量ISO(umol/g干重)'):
        self.dataframe = dataframe.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        self.image_path_column = image_path_column
        self.label_column = label_column

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_filename = self.dataframe.iloc[idx][self.image_path_column]
        img_path = os.path.join(self.img_dir, img_filename)
        
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            print(f"ERROR: Image file not found {img_path}. Please check csv_path and img_dir in your config.")
            # Consider how to handle this: raise error, return None, or pre-filter.
            # For now, raising error to make it explicit.
            raise
        except Exception as e:
            print(f"Warning: Error loading image {img_path}: {e}. Returning None, None.")
            return None, None # Requires collate_fn to handle None

        label_value = self.dataframe.iloc[idx][self.label_column]
        label = torch.tensor(float(label_value), dtype=torch.float32).unsqueeze(0) # Ensure [1] for MSELoss

        if self.transform:
            image = self.transform(image)
        
        return image, label

class LeafRegressionDataModule(LightningDataModule):
    def __init__(self,
                 hparams_view: object, # For transforms and other global settings from args/YAML
                 csv_path: str,
                 img_dir: str,
                 image_path_column: str = 'image_path',
                 label_column: str = '萝卜硫苷含量ISO(umol/g干重)',
                 batch_size: int = 32,
                 batch_size_eva: int = 32,
                 num_workers: int = 4,
                 train_frac: float = 0.8,
                 val_frac: float = 0.1, # Test fraction will be 1.0 - train_frac - val_frac
                 random_state: int = 42,
                 pin_memory: bool = True,
                 drop_last_train: bool = False, # Typically False for regression
                 **kwargs):
        super().__init__()
        self.save_hyperparameters(ignore=['hparams_view'])
        
        self.hparams_view_ref = hparams_view
        # Other attributes like self.csv_path are now in self.hparams
        
        self.train_dataset: Optional[Dataset] = None
        self.val_dataset: Optional[Dataset] = None
        self.test_dataset: Optional[Dataset] = None

    def prepare_data(self):
        if not os.path.exists(self.hparams.csv_path):
            raise FileNotFoundError(f"CSV file not found: {self.hparams.csv_path}")
        # Basic check for label column
        temp_df = pd.read_csv(self.hparams.csv_path, nrows=1) # Read only one row to check columns
        if self.hparams.label_column not in temp_df.columns:
            raise ValueError(f"Label column '{self.hparams.label_column}' not found in CSV {self.hparams.csv_path}")
        if self.hparams.image_path_column not in temp_df.columns:
            raise ValueError(f"Image path column '{self.hparams.image_path_column}' not found in CSV {self.hparams.csv_path}")


    def setup(self, stage: Optional[str] = None):
        full_df = pd.read_csv(self.hparams.csv_path)

        test_frac = 1.0 - self.hparams.train_frac - self.hparams.val_frac
        if not (self.hparams.train_frac > 0 and self.hparams.val_frac > 0 and test_frac >= -1e-9 and \
                abs(self.hparams.train_frac + self.hparams.val_frac + test_frac - 1.0) < 1e-9):
             raise ValueError(f"Train ({self.hparams.train_frac}), val ({self.hparams.val_frac}), and derived test ({test_frac}) fractions are problematic.")

        train_val_df, test_df_split = pd.DataFrame(columns=full_df.columns), pd.DataFrame(columns=full_df.columns)
        if test_frac > 1e-9:
            train_val_df, test_df_split = train_test_split(
                full_df, test_size=test_frac, random_state=self.hparams.random_state
            )
        else:
            train_val_df = full_df
        
        if len(train_val_df) > 0:
            denominator_train_val = self.hparams.train_frac + self.hparams.val_frac
            if denominator_train_val <= 1e-9:
                 raise ValueError("Sum of train_frac and val_frac cannot be zero if train_val_df is not empty.")
            relative_val_frac = self.hparams.val_frac / denominator_train_val
            
            if abs(relative_val_frac) < 1e-9 :
                 train_df_split = train_val_df
                 val_df_split = pd.DataFrame(columns=full_df.columns)
            elif abs(relative_val_frac - 1.0) < 1e-9:
                 train_df_split = pd.DataFrame(columns=full_df.columns)
                 val_df_split = train_val_df
            else:
                train_df_split, val_df_split = train_test_split(
                    train_val_df, test_size=relative_val_frac, random_state=self.hparams.random_state
                )
        else:
            train_df_split = pd.DataFrame(columns=full_df.columns)
            val_df_split = pd.DataFrame(columns=full_df.columns)
        
        current_image_size = getattr(self.hparams_view_ref, 'image_size', 224)
        train_transform = build_imagenet_transform(is_train=True, args=self.hparams_view_ref, image_size=current_image_size)
        val_test_transform = build_imagenet_transform(is_train=False, args=self.hparams_view_ref, image_size=current_image_size)

        if stage == "fit" or stage is None:
            self.train_dataset = LeafRegressionDataset(
                train_df_split, self.hparams.img_dir, train_transform, self.hparams.image_path_column, self.hparams.label_column)
            self.val_dataset = LeafRegressionDataset(
                val_df_split, self.hparams.img_dir, val_test_transform, self.hparams.image_path_column, self.hparams.label_column)
        if stage == "test" or stage is None or stage == "predict":
            self.test_dataset = LeafRegressionDataset(
                test_df_split, self.hparams.img_dir, val_test_transform, self.hparams.image_path_column, self.hparams.label_column)
        
        print(f"DataModule setup (Regression): Train: {len(train_df_split)}, Val: {len(val_df_split)}, Test: {len(test_df_split)}")

    def train_dataloader(self):
        if not self.train_dataset: self.setup(stage='fit')
        return TorchDataLoader(self.train_dataset, batch_size=self.hparams.batch_size, shuffle=True,
                               num_workers=self.hparams.num_workers, pin_memory=self.hparams.pin_memory,
                               drop_last=self.hparams.drop_last_train, collate_fn=collate_fn_skip_none_classification)

    def val_dataloader(self):
        if not self.val_dataset: self.setup(stage='fit')
        return TorchDataLoader(self.val_dataset, batch_size=self.hparams.batch_size_eva, shuffle=False,
                               num_workers=self.hparams.num_workers, pin_memory=self.hparams.pin_memory,
                               collate_fn=collate_fn_skip_none_classification)

    def test_dataloader(self):
        if not self.test_dataset: self.setup(stage='test')
        return TorchDataLoader(self.test_dataset, batch_size=self.hparams.batch_size_eva, shuffle=False,
                               num_workers=self.hparams.num_workers, pin_memory=self.hparams.pin_memory,
                               collate_fn=collate_fn_skip_none_classification)
    
    def predict_dataloader(self):
        if not self.test_dataset: self.setup(stage='predict')
        return TorchDataLoader(self.test_dataset, batch_size=self.hparams.batch_size_eva, shuffle=False,
                               num_workers=self.hparams.num_workers, pin_memory=self.hparams.pin_memory,
                               collate_fn=collate_fn_skip_none_classification)

    @property
    def num_classes(self) -> int:
        return 1 # For regression tasks, num_classes is 1 (outputting a single continuous value)


# ---- Added for Multi-Modal Fusion Task ----

class MultiModalDataset(Dataset):
    def __init__(self,
                 dataframe: pd.DataFrame,
                 img_dir: str,
                 transform: Optional[Callable] = None,
                 image_path_column: str = 'image_path',
                 text_feature_columns: list = None,
                 label_column: str = '萝卜硫苷含量ISO(umol/g干重)'):
        """
        Args:
            dataframe (pd.DataFrame): DataFrame containing image filenames, text features, and labels.
            img_dir (str): Directory with all images.
            transform (callable, optional): Optional transform to be applied on an image sample.
            image_path_column (str): Name of the column for image filenames.
            text_feature_columns (list): List of column names for text features.
            label_column (str): Name of the column for labels.
        """
        self.dataframe = dataframe.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        self.image_path_column = image_path_column
        self.text_feature_columns = text_feature_columns
        self.label_column = label_column

        # Extract and convert text features to a numpy array for efficiency
        self.text_features = self.dataframe[self.text_feature_columns].values.astype(np.float32)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        # Image processing
        img_filename = self.dataframe.iloc[idx][self.image_path_column]
        img_path = os.path.join(self.img_dir, img_filename)
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
        except Exception as e:
            print(f"Warning: Error loading image {img_path}: {e}. Returning None.")
            return None # Handled by collate_fn

        # Text features processing
        text_feats = torch.tensor(self.text_features[idx], dtype=torch.float32)

        # Label processing
        label_value = self.dataframe.iloc[idx][self.label_column]
        label = torch.tensor(float(label_value), dtype=torch.float32)

        return image, text_feats, label

class MultiModalDataModule(LightningDataModule):
    def __init__(self,
                 hparams_view: object,
                 # Correctly define the two separate CSV paths
                 image_label_csv_path: str,
                 text_features_csv_path: str,
                 img_dir: str,
                 image_path_column: str = 'image_path',
                 text_feature_columns: list = None,
                 label_column: str = '萝卜硫苷含量ISO(umol/g干重)',
                 batch_size: int = 32,
                 num_workers: int = 4,
                 train_frac: float = 0.8,
                 val_frac: float = 0.1,
                 random_state: int = 42,
                 pin_memory: bool = True,
                 **kwargs):
        super().__init__()
        self.save_hyperparameters(ignore=['hparams_view'])
        self.hparams_view_ref = hparams_view
        self.full_df = None

    def prepare_data(self):
        # Load the two separate CSVs and merge them by index, as per the original script logic
        print("--- Preparing Multi-Modal Data ---")
        if not os.path.exists(self.hparams.image_label_csv_path):
            raise FileNotFoundError(f"Image/Label CSV file not found: {self.hparams.image_label_csv_path}")
        if not os.path.exists(self.hparams.text_features_csv_path):
            raise FileNotFoundError(f"Text Features CSV file not found: {self.hparams.text_features_csv_path}")

        # Load dataframes
        image_label_df = pd.read_csv(self.hparams.image_label_csv_path)
        text_features_df = pd.read_csv(self.hparams.text_features_csv_path)

        # Validate columns
        if self.hparams.image_path_column not in image_label_df.columns:
             raise ValueError(f"Image path column '{self.hparams.image_path_column}' not found in {self.hparams.image_label_csv_path}")
        if self.hparams.label_column not in image_label_df.columns:
             raise ValueError(f"Label column '{self.hparams.label_column}' not found in {self.hparams.image_label_csv_path}")
        for col in self.hparams.text_feature_columns:
            if col not in text_features_df.columns:
                raise ValueError(f"Text feature column '{col}' not found in {self.hparams.text_features_csv_path}")

        # Select relevant parts and merge based on index
        image_data = image_label_df[[self.hparams.image_path_column, self.hparams.label_column]]
        text_data = text_features_df[self.hparams.text_feature_columns]

        if len(image_data) != len(text_data):
            raise ValueError(f"Row count mismatch between CSV files: {len(image_data)} vs {len(text_data)}")

        # Concat horizontally assuming the order is the same
        self.full_df = pd.concat([image_data.reset_index(drop=True), text_data.reset_index(drop=True)], axis=1)
        print(f"Successfully loaded and merged data. Total samples: {len(self.full_df)}")

    def setup(self, stage: Optional[str] = None):
        if self.full_df is None:
            self.prepare_data()

        # For reviewer submission: 
        # Skip train/test split. Use the full loaded dataset (sample data) for testing/prediction.
        print("Reviewer Submission Mode: Using full sample data for evaluation (no split).")
        
        current_image_size = getattr(self.hparams_view_ref, 'image_size', 224)
        # Use validation transform for robust evaluation
        val_test_transform = build_imagenet_transform(is_train=False, args=self.hparams_view_ref, image_size=current_image_size)

        # Assign full dataframe to test_dataset
        self.test_dataset = MultiModalDataset(
            self.full_df, 
            self.hparams.img_dir, 
            val_test_transform, 
            self.hparams.image_path_column,
            self.hparams.text_feature_columns, 
            self.hparams.label_column
        )
        
        # Also assign to train/val to avoid errors if accessed, though they shouldn't be used
        self.val_dataset = self.test_dataset
        self.train_dataset = self.test_dataset 
            
        print(f"MultiModalDataModule setup: Test (Sample) Data: {len(self.test_dataset)}")

    def train_dataloader(self):
        return TorchDataLoader(self.train_dataset, batch_size=self.hparams.batch_size, shuffle=True,
                               num_workers=self.hparams.num_workers, pin_memory=self.hparams.pin_memory,
                               collate_fn=collate_fn_skip_none_classification)

    def val_dataloader(self):
        return TorchDataLoader(self.val_dataset, batch_size=self.hparams.batch_size, shuffle=False,
                               num_workers=self.hparams.num_workers, pin_memory=self.hparams.pin_memory,
                               collate_fn=collate_fn_skip_none_classification)

    def test_dataloader(self):
        if not self.test_dataset: self.setup(stage='test')
        return TorchDataLoader(self.test_dataset, batch_size=self.hparams.batch_size, shuffle=False,
                               num_workers=self.hparams.num_workers, pin_memory=self.hparams.pin_memory,
                               collate_fn=collate_fn_skip_none_classification)
    
    def predict_dataloader(self):
        # For prediction, we usually use the same data as for testing.
        if not self.test_dataset: self.setup(stage='predict')
        return self.test_dataloader()

    @property
    def num_classes(self) -> int:
        return 1 # Regression task