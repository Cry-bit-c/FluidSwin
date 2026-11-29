from dataclasses import dataclass, field
from pathlib import Path
import logging
from datetime import datetime

@dataclass
class Config:
    # Dataset directories
    train_dir: Path = Path('/root/autodl-tmp/image_folder/train')
    val_dir: Path = Path('/root/autodl-tmp/image_folder/val')
    test_dir: Path = Path('/root/autodl-tmp/image_folder/test')
    data_dir: Path = Path('/root/autodl-tmp/image_folder')  # For auto_split mode
    
    # Dataset splitting settings
    auto_split: bool = False  # Whether to use auto split mode
    train_ratio: float = 0.7  # Ratio of dataset for training
    val_ratio: float = 0.15   # Ratio of dataset for validation
    # Remaining ratio (1 - train_ratio - val_ratio) for testing
    
    # Training settings
    image_size: int = 224
    batch_size: int = 64
    num_epochs: int = 30
    learning_rate: float = 0.00005
    # learning_rate: float = 0.001
    num_classes: int = 5
    classes: list = field(default_factory=lambda: ['Normal', 'Doubtful', 'Mild', 'Moderate', 'Severe'])
    seed: int = 42
    target_index: str = 'val_acc'  # Metric for selecting best model
    cuda: str = 'cuda:0'
    augmentation_factor: int = 3
    patience: int = 100  # Early stopping patience
    scheduler_patience: int = 50  # LR scheduler patience
    num_samples_per_class: int = 10  # Samples per class
    is_accumulative: bool = False  # Use cumulative cross-entropy loss or not
    weight_decay: float = 5e-2
    dropout_p: float = 0
    label_smoothing: float = 0.1
    focal_loss_gamma: float = 2.0

    evaluate_test: bool = True  # Evaluate test set after training
    test_each_epoch: bool = True  # Test after each epoch during training
    
    # Output directories
    timestamp_dir: Path = Path(f'logs_0127_1/SwinBiFPN_LNN_Modulator_{datetime.now().strftime("%Y%m%d_%H%M%S")}')
    output_dir: Path = timestamp_dir / 'output'
    model_dir: Path = timestamp_dir / 'models'
    log_file: Path = timestamp_dir / 'train.log'
    log_level: int = logging.INFO

    # Model settings
    use_online_weight: bool = False # Due to poor connection, we use offline weights
    model_variant: str = 'SwinBiFPN_LNNGate'# 'Swin4model_LNN4'
    weights_path: str = '/root/autodl-tmp/pretrained_weights/swin_base_patch4_window7_224.pth'# '/root/autodl-tmp/2stage_LNN_20260116/knee_kl_0302_SwinLNN_abaltion1/ablation_study/best_LNNGate_model_reverse/best_model_exp_1_acc_71.20.pth'

    # BiFPN相关配置
    bifpn_num_repeats: int = 2  # BiFPN重复次数，0表示不使用BiFPN
    bifpn_out_channels: int = 128  # BiFPN输出通道数

    # 空间注意力配置
    use_spatial_attention: bool = True  # 是否使用空间注意力
    attention_kernel_size: int = 7  # 注意力核大小

    # 特征提取层配置
    # feature_indices: tuple = (0, 1, 2)  # 使用哪些特征层
    feature_indices: tuple = (0, 1, 2, 3)

    # 损失函数配置
    loss_type: str = "focal"  # ce, focal, cumulative

    """===============LNN相关配置==============="""
    hidden_dim: int = 64
    gate_lamda: float = 0.02

    # weights_paths_04: str = "/root/autodl-tmp/2stage_LNN_20260116/knee_kl_0112_2class_4model/logs_2class_0116/20260116_102411_swin_with_fpn_04/models/model_best_val_acc.pth"
    # weights_paths_03: str = "/root/autodl-tmp/2stage_LNN_20260116/knee_kl_0112_2class_4model/logs_2class_0116/20260116_103620_swin_with_fpn_03/models/model_best_val_acc.pth"
    # weights_paths_02: str = "/root/autodl-tmp/2stage_LNN_20260116/knee_kl_0112_2class_4model/logs_2class_0116/20260116_105051_swin_with_fpn_02/models/model_best_val_acc.pth"
    # weights_paths_01: str = "/root/autodl-tmp/2stage_LNN_20260116/knee_kl_0112_2class_4model/logs_2class_0116/20260116_110617_swin_with_fpn_01/models/model_best_val_acc.pth"

    # weights_paths_04: str = "/root/autodl-tmp/2stage_LNN_20260116/knee_kl_0112_2class_4model/logs_2class_0123/20260123_141958_swin_with_fpn_04/models/model_best_val_acc.pth"
    # weights_paths_03: str = "/root/autodl-tmp/2stage_LNN_20260116/knee_kl_0112_2class_4model/logs_2class_0123/20260123_142838_swin_with_fpn_03/models/model_best_val_acc.pth"
    # weights_paths_02: str = "/root/autodl-tmp/2stage_LNN_20260116/knee_kl_0112_2class_4model/logs_2class_0123/20260123_144110_swin_with_fpn_02/models/model_best_val_acc.pth"
    # weights_paths_01: str = "/root/autodl-tmp/2stage_LNN_20260116/knee_kl_0112_2class_4model/logs_2class_0123/20260123_145352_swin_with_fpn_01/models/model_best_val_acc.pth"
    # embedding_size: int =1
    # hidden_size: int= 256
    # description: str="Swin_LNN(CfC outputs the result of classification directly ).The param of Swin_BiFPN is frozen ,4 2class model: KL4/KL3, KL3/KL2, KL2/KL1, KL1/KL0,feature_squence:(01->02->03->04), With MLP in LNN layer"
