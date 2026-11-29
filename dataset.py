import os
import random
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, Any

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset, Subset
from config import Config

class ExpandedDataset(Dataset):
    def __init__(self, dataset: Dataset, base_transform: transforms.Compose, 
                 augment_transform: transforms.Compose, config: Config):
        """
        A dataset wrapper that expands the original dataset with augmented versions.
        
        Args:
            dataset: Original dataset (e.g., ImageFolder without transform)
            base_transform: Basic preprocessing transforms (e.g., Resize, CenterCrop, Normalization)
            augment_transform: Augmentation transforms
            augmentation_factor: Number of augmented versions per original image (including original)
        """
        self.dataset = dataset
        self.base_transform = base_transform
        self.augment_transform = augment_transform
        self.config = config

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        orig_index = index // self.config.augmentation_factor
        img, label = self.dataset[orig_index]
        
        if index % self.config.augmentation_factor == 0:
            return self.base_transform(img), label
        else:
            return self.augment_transform(img), label

    def __len__(self) -> int:
        return len(self.dataset) * self.config.augmentation_factor
    
    @property
    def targets(self):
        if not hasattr(self, '_cached_targets'):
            self._cached_targets = [label for _, label in self]
        return self._cached_targets

def create_transform(image_size: int, train: bool = True) -> transforms.Compose:
    """
    Create transforms for training or validation.
    
    Args:
        image_size: Size of the input images
        train: Whether to create training transforms (with augmentation) or validation transforms
    
    Returns:
        A Compose object containing the transforms
    """
    if train:
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=20, expand=False),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x + torch.randn(x.size()) * 0.01),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
        ])

class DatasetManager:
    def __init__(self, config):
        """
        Initialize the dataset manager with configuration.
        
        Args:
            config: Configuration object containing dataset parameters
        """
        self.config = config
        
        # Set random seed
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        
        # Create transforms
        self.train_transform = create_transform(config.image_size, train=True)
        self.val_transform = create_transform(config.image_size, train=False)
        
        # Initialize dataset attributes
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None

    def _create_dataloader(self, dataset: Dataset, shuffle: bool = False) -> DataLoader:
        """Helper method to create a DataLoader."""
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=shuffle,
            num_workers=4,  # Could be configurable
            pin_memory=True
        )

    def _split_dataset(self, dataset: Dataset) -> Tuple[Subset, Subset, Subset]:
        """Split a dataset into train, validation, and test sets."""
        total_size = len(dataset)
        indices = list(range(total_size))
        random.shuffle(indices)
        
        train_size = int(total_size * self.config.train_ratio)
        val_size = int(total_size * self.config.val_ratio)
        
        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]
        
        return (
            Subset(dataset, train_indices),
            Subset(dataset, val_indices),
            Subset(dataset, test_indices)
        )

    def setup(self) -> None:
        """
        Setup datasets based on configuration.
        If auto_split is False, uses separate train/val/test directories.
        If auto_split is True, automatically splits a single directory.
        """
        if not self.config.auto_split:
            # Fixed split mode - using separate directories
            train_dir = self.config.train_dir
            val_dir = self.config.val_dir
            test_dir = self.config.test_dir
            
            if not all(d.exists() for d in [train_dir, val_dir, test_dir]):
                raise ValueError(f"One or more dataset directories not found: {train_dir}, {val_dir}, {test_dir}")
            
            # Load datasets
            raw_train_dataset = datasets.ImageFolder(root=train_dir)
            self.val_dataset = datasets.ImageFolder(root=val_dir, transform=self.val_transform)
            self.test_dataset = datasets.ImageFolder(root=test_dir, transform=self.val_transform)
            
            # Create expanded training dataset
            self.train_dataset = ExpandedDataset(
                dataset=raw_train_dataset,
                base_transform=self.val_transform,
                augment_transform=self.train_transform,
                config=self.config
            )
            
        else:
            # Auto split mode - using a single directory
            data_dir = Path(self.config.data_dir)
            
            if not data_dir.exists():
                raise ValueError(f"Data directory {data_dir} not found!")
            
            # Load full dataset
            full_dataset = datasets.ImageFolder(root=data_dir)
            
            # Split dataset
            train_subset, val_subset, test_subset = self._split_dataset(full_dataset)
            
            # Apply transforms
            # For train dataset
            self.train_dataset = ExpandedDataset(
                dataset=train_subset,
                base_transform=self.val_transform,
                augment_transform=self.train_transform,
                config=self.config
            )
            
            # For validation and test datasets
            # Note: We need to explicitly apply transforms to subsets
            self.val_dataset = datasets.ImageFolder(
                root=data_dir,
                transform=self.val_transform
            )
            self.val_dataset.samples = [full_dataset.samples[i] for i in val_subset.indices]
            self.val_dataset.targets = [full_dataset.targets[i] for i in val_subset.indices]
            
            self.test_dataset = datasets.ImageFolder(
                root=data_dir,
                transform=self.val_transform
            )
            self.test_dataset.samples = [full_dataset.samples[i] for i in test_subset.indices]
            self.test_dataset.targets = [full_dataset.targets[i] for i in test_subset.indices]
            
        
        # Create dataloaders
        self.train_loader = self._create_dataloader(self.train_dataset, shuffle=True)
        self.val_loader = self._create_dataloader(self.val_dataset)
        self.test_loader = self._create_dataloader(self.test_dataset)

    def get_dataset_info(self) -> Dict[str, Any]:
        """Return information about the datasets."""
        return {
            'train_size': len(self.train_dataset),
            'val_size': len(self.val_dataset),
            'test_size': len(self.test_dataset)
        } 