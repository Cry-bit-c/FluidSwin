import os
# 设置环境变量
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import logging
import json
import random
from pathlib import Path
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

from model import create_model
from dataset import DatasetManager
from train import Trainer
from evaluate import Evaluator
from loss import CumulativeCrossEntropyLoss, FocalLoss, CrossEntropyLoss
from loss import SemanticAwareGateLoss
from config import Config

def set_seed(seed: int):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def get_device(config: Config):
    """Get the device (CPU/GPU) to use for training."""
    return torch.device(config.cuda if torch.cuda.is_available() else 'cpu')

def create_loss_function(config: Config, weights):
    """根据配置创建损失函数"""
    if config.loss_type == "cumulative" or config.is_accumulative:
        cls_loss= CumulativeCrossEntropyLoss(
            config.num_classes, 
            weight=torch.tensor(weights, dtype=torch.float32), 
            label_smoothing=config.label_smoothing
        )
    elif config.loss_type == "focal":
        cls_loss= FocalLoss(
            alpha=torch.tensor(weights, dtype=torch.float32),
            gamma=config.focal_loss_gamma, 
            reduction='mean', 
            label_smoothing=config.label_smoothing
        )
    elif config.loss_type == "ce":
        cls_loss= CrossEntropyLoss(
            weight=torch.tensor(weights, dtype=torch.float32),
            reduction='mean',
            label_smoothing=config.label_smoothing
        )
    else:
        raise ValueError(f"未知的损失函数类型: {config.loss_type}")
    
    gate_loss = SemanticAwareGateLoss()
    return cls_loss, gate_loss

def main():
    # Use default configuration
    config = Config()
    # ========== 新增：根据loss_type自动设置is_accumulative ==========
    if config.loss_type == 'cumulative':
        config.is_accumulative = True
    else:
        # 其他损失函数类型保持False（恢复默认值）
        config.is_accumulative = False
    # ==============================================================
    
    # Set random seed for reproducibility
    set_seed(config.seed)
    
    # Get device for training
    device = get_device(config)

    # Create necessary output directories
    config.timestamp_dir.mkdir(parents=True, exist_ok=True)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.model_dir.mkdir(parents=True, exist_ok=True)

    # Set up logging
    logging.basicConfig(
        level=config.log_level,
        format='[%(asctime)s] %(levelname)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.FileHandler(config.log_file), logging.StreamHandler()]
    )
    logging.info(f'Using device: {device}')
    logging.info(f"All outputs will be saved to: {config.timestamp_dir}")

    # Save configuration to JSON file
    config_path = config.timestamp_dir / 'config.json'
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump({k: str(v) if isinstance(v, Path) else v for k, v in config.__dict__.items()}, f, indent=4)
    logging.info(f'Configuration saved to {config_path}')

    # Prepare datasets using DatasetManager
    dataset_manager = DatasetManager(config)
    dataset_manager.setup()
    
    # Get data loaders
    train_loader = dataset_manager.train_loader
    val_loader = dataset_manager.val_loader
    test_loader = dataset_manager.test_loader
    
    # Log dataset information
    dataset_info = dataset_manager.get_dataset_info()
    logging.info(f"Training set size: {dataset_info['train_size']}")
    logging.info(f"Validation set size: {dataset_info['val_size']}")
    logging.info(f"Test set size: {dataset_info['test_size']}")

    # Create model
    model = create_model(config)
    logging.info(model)
    model.to(device)

    # Compute class weights for balanced loss
    targets = dataset_manager.train_dataset.targets
    weights = compute_class_weight(class_weight='balanced', classes=np.arange(config.num_classes), y=targets)
    logging.info(f'Class weights: {weights}')

    # Set up loss function
    cls_criterion, gate_criterion = create_loss_function(config, weights)
    cls_criterion = cls_criterion.to(device)
    gate_criterion = gate_criterion.to(device)

    # Set up optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.1, patience=config.scheduler_patience
    )

    # Create TensorBoard writers
    train_writer = SummaryWriter(log_dir=Path(config.output_dir) / 'train')
    test_writer = SummaryWriter(log_dir=Path(config.output_dir) / 'test')
    
    # Create evaluator
    evaluator = Evaluator(
        writer=train_writer,
        save_dir=config.output_dir
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        cls_criterion=cls_criterion,
        gate_criterion=gate_criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config=config,
        evaluator=evaluator,
        classes=config.classes,
        lamda=config.gate_lamda
    )
    
    # Define metrics and plots for training and validation
    target_metrics = ['loss', 'accuracy', 'f1_score', 'recall', 'precision', 'specificity', 'auc']
    val_plots = ['confusion_matrix', 'confusion_matrix_counts']  # Plots during validation
    
    # Train model
    logging.info("Starting training...")
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader if config.test_each_epoch else None,  # 根据配置决定是否在每轮后测试
        max_epochs=config.num_epochs,
        target_metrics=target_metrics,
        target_plots=val_plots,
        target_learning_curve=target_metrics  # 确保记录所有指标的学习曲线
    )
    
    # Save best model
    model_path = Path(config.model_dir) / f'model_best_{config.target_index}.pth'
    trainer.save_model(model_path)
    
    # Evaluate on test set if configured
    if config.evaluate_test:
        # Create test evaluator
        test_evaluator = Evaluator(
            writer=test_writer,
            save_dir=config.output_dir / 'test'
        )
        
        # Switch the evaluator for test set evaluation
        original_evaluator = trainer.evaluator
        trainer.evaluator = test_evaluator
        
        # Define metrics and plots for test evaluation
        test_plots = ['confusion_matrix', 'confusion_matrix_counts', 'roc_curve']
        
        # Evaluate on test set
        logging.info("Evaluating on test set...")
        trainer.test(
            test_loader=test_loader,
            target_metrics=target_metrics,
            target_plots=test_plots
        )
        
        # Restore original evaluator
        trainer.evaluator = original_evaluator
        
        # Close test writer
        test_evaluator.close()
    
    # Close writers
    evaluator.close()
    train_writer.close()
    
    logging.info("Training and evaluation completed.")

if __name__ == '__main__':
    main() 