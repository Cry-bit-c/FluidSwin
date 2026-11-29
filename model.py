# model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from dataclasses import dataclass
from typing import Type, Dict
from pathlib import Path
import logging
import re

from config import Config

# 配置日志
logger = logging.getLogger(__name__)

class SpatialAttention(nn.Module):
    """
    简化版 CBAM 空间注意力：
      - 对通道维做 max/avg pooling，拼接后用 conv+sigmoid 生成空间注意力图
      - 将注意力图与输入特征相乘，强化显著空间位置
    """
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        assert kernel_size in (3, 7), "kernel_size must be 3 or 7"
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        avg_out = torch.mean(x, dim=1, keepdim=True)         # [B, 1, H, W]
        max_out, _ = torch.max(x, dim=1, keepdim=True)       # [B, 1, H, W]
        y = torch.cat([avg_out, max_out], dim=1)             # [B, 2, H, W]
        y = self.conv(y)                                     # [B, 1, H, W]
        attention = self.sigmoid(y)                          # [B, 1, H, W]
        return x * attention                                 # 广播相乘

class FPN(nn.Module):
    def __init__(self, in_channels_list, out_channels):
        super(FPN, self).__init__()
        self.lateral_convs = nn.ModuleList()
        self.output_convs = nn.ModuleList()
        self.spatial_attns = nn.ModuleList()
        self.upsample_attns = nn.ModuleList()  # New set of spatial attention modules for upsampled features

        for in_channels in in_channels_list:
            lateral_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
            output_conv = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            self.lateral_convs.append(lateral_conv)
            self.output_convs.append(output_conv)

            self.spatial_attns.append(SpatialAttention())
            self.upsample_attns.append(SpatialAttention())  # Add attention for upsampled features

    def forward(self, inputs):
        # inputs 是来自不同阶段的特征图列表
        lateral_features = [
            lateral_conv(x) for lateral_conv, x in zip(self.lateral_convs, inputs)
        ]

        # 从最顶层（最小分辨率）开始
        last_feature = lateral_features[-1]
        fused_features = [last_feature]

        for idx, lateral in enumerate(reversed(lateral_features[:-1])):
            # 对上采样特征应用空间注意力
            upsampled = F.interpolate(last_feature, scale_factor=2, mode='nearest')
            spatial_attn_idx = len(self.spatial_attns) - 1 - idx
            
            # 分别对低级特征和上采样特征应用空间注意力
            lateral_attn = self.spatial_attns[spatial_attn_idx](lateral)
            upsampled_attn = self.upsample_attns[spatial_attn_idx](upsampled)
            
            # 将两个注意力增强的特征相加
            last_feature = lateral_attn + upsampled_attn
            fused_features.insert(0, last_feature)

        # 应用输出卷积
        output_features = [
            output_conv(feature) for output_conv, feature in zip(self.output_convs, fused_features)
        ]

        return output_features

class WeightedFeatureFusion(nn.Module):
    """
    BiFPN的加权特征融合模块：
      - 使用可学习权重自适应融合不同尺度特征
      - 通过Sigmoid保证权重为正并归一化
    """
    def __init__(self, num_features):
        super(WeightedFeatureFusion, self).__init__()
        # 为每个输入特征图创建可学习的权重参数
        self.weights = nn.Parameter(torch.ones(num_features, dtype=torch.float32))
        self.eps = 1e-4  # 小值防止除零

    def forward(self, features):
        # 对权重进行归一化
        weights = F.sigmoid(self.weights)
        normalized_weights = weights / (torch.sum(weights) + self.eps)
        
        # 加权融合特征
        output = 0
        for i, feature in enumerate(features):
            output += feature * normalized_weights[i]
            
        return output

class BiFPN(nn.Module):
    """
    双向特征金字塔网络 (BiFPN):
      - 包含自顶向下和自底向上的双向连接
      - 使用加权特征融合增强表征能力
      - 多次重复 BiFPN 层以获得更好的特征层次
    """
    def __init__(self, in_channels_list, out_channels, num_repeats=3):
        super(BiFPN, self).__init__()
        self.num_levels = len(in_channels_list)
        self.out_channels = out_channels
        self.num_repeats = num_repeats
        
        # 输入投影层，将不同深度的特征映射到相同通道数
        self.input_convs = nn.ModuleList()
        for in_channels in in_channels_list:
            self.input_convs.append(
                nn.Conv2d(in_channels, out_channels, kernel_size=1)
            )
        
        # 创建BiFPN层
        self.bifpn_layers = nn.ModuleList()
        for _ in range(num_repeats):
            # 每个BiFPN层包含从上到下和从下到上的路径
            bifpn_layer = nn.ModuleDict({
                # 从上到下路径（与FPN类似）
                'td_convs': nn.ModuleList([
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
                    for _ in range(self.num_levels - 1)
                ]),
                'td_weights': nn.ModuleList([
                    WeightedFeatureFusion(2)  # 融合上层和同层特征
                    for _ in range(self.num_levels - 1)
                ]),
                
                # 从下到上路径（新增）
                'bu_convs': nn.ModuleList([
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
                    for _ in range(self.num_levels - 1)
                ]),
                'bu_weights': nn.ModuleList([
                    WeightedFeatureFusion(2 if i == 0 else 3)  # 底层只有2个输入，其他有3个
                    for i in range(self.num_levels - 1)
                ]),
                
                # 空间注意力模块
                'td_attns': nn.ModuleList([
                    SpatialAttention()
                    for _ in range(self.num_levels - 1)
                ]),
                'bu_attns': nn.ModuleList([
                    SpatialAttention()
                    for _ in range(self.num_levels - 1)
                ])
            })
            self.bifpn_layers.append(bifpn_layer)
            
    def forward(self, inputs):
        # 首先投影所有输入特征到相同通道维度
        features = [conv(feature) for conv, feature in zip(self.input_convs, inputs)]
        
        # 处理每个BiFPN层
        for bifpn_layer in self.bifpn_layers:
            # 保存原始特征用于跳跃连接
            original_features = features.copy()
            
            # ==== 自顶向下路径 (类似FPN) ====
            td_features = [features[-1]]  # 从最顶层开始
            
            # 从上到下处理每一层（跳过顶层）
            for level in range(self.num_levels - 2, -1, -1):
                # 1. 上采样上层特征
                higher_feature = F.interpolate(
                    td_features[0], scale_factor=2, mode='nearest'
                )
                
                # 2. 加权特征融合: 上层特征 + 当前原始特征
                inputs_to_fuse = [
                    bifpn_layer['td_attns'][self.num_levels - level - 2](higher_feature),
                    original_features[level]
                ]
                fused_feature = bifpn_layer['td_weights'][self.num_levels - level - 2](inputs_to_fuse)
                fused_feature = bifpn_layer['td_convs'][self.num_levels - level - 2](fused_feature)
                
                # 插入到列表头部，保持自上而下的特征顺序
                td_features.insert(0, fused_feature)
            
            # ==== 自底向上路径 (BiFPN特有) ====
            bu_features = [td_features[0]]  # 从最底层开始
            
            # 从下到上处理每一层（跳过底层）
            for level in range(1, self.num_levels):
                # 1. 下采样下层特征
                lower_feature = F.adaptive_avg_pool2d(
                    bu_features[-1], 
                    output_size=(td_features[level].shape[2], td_features[level].shape[3])
                )
                
                if level == 1:
                    # 底部第一次上行: 融合下层和当前td特征
                    inputs_to_fuse = [
                        bifpn_layer['bu_attns'][level-1](lower_feature),
                        td_features[level]
                    ]
                else:
                    # 其他层: 融合下层、当前td特征和原始特征
                    inputs_to_fuse = [
                        bifpn_layer['bu_attns'][level-1](lower_feature),
                        td_features[level],
                        original_features[level]
                    ]
                
                fused_feature = bifpn_layer['bu_weights'][level-1](inputs_to_fuse)
                fused_feature = bifpn_layer['bu_convs'][level-1](fused_feature)
                
                # 添加到列表末尾，保持自下而上的特征顺序
                bu_features.append(fused_feature)
            
            # 更新特征列表用于下一层或输出
            features = bu_features
        
        return features

class ResNetClassifier(nn.Module):
    def __init__(self, config: Config):
        super(ResNetClassifier, self).__init__()
        self.config = config

        # 加载 ResNet 模型
        self.model = timm.create_model(
            config.model_variant,
            pretrained=config.use_online_weight
        )

        # 获取 ResNet 的分类头输入特征维度
        if hasattr(self.model, 'fc'):
            in_features = self.model.fc.in_features
            # 替换分类头
            self.model.fc = nn.Linear(in_features, config.num_classes)
        else:
            raise AttributeError(f"模型 {config.model_variant} 没有 'fc' 属性。")

        # 初始化新的分类头
        self._init_weights()

        # 加载自定义权重（如果提供）
        if config.weights_path:
            self.load_weights(config.weights_path)

    def _init_weights(self):
        if isinstance(self.model.fc, nn.Linear):
            nn.init.xavier_uniform_(self.model.fc.weight)
            if self.model.fc.bias is not None:
                nn.init.constant_(self.model.fc.bias, 0)

    def load_weights(self, weights_path: str):
        weights_file = Path(weights_path)
        if not weights_file.is_file():
            raise FileNotFoundError(f"权重文件未找到: {weights_path}")

        try:
            # 尝试使用 weights_only=True 来加载权重（适用于 PyTorch 2.0+）
            state_dict = torch.load(weights_path, map_location='cpu', weights_only=True)
        except TypeError:
            # 如果不支持 weights_only 参数，则加载整个 state_dict
            state_dict = torch.load(weights_path, map_location='cpu')
            logger.warning("当前 PyTorch 版本不支持 'weights_only' 参数。请考虑升级以消除 FutureWarning。")

        # 加载模型权重，跳过分类头
        model_state_dict = self.model.state_dict()
        backbone_state_dict = {k: v for k, v in state_dict.items() if k in model_state_dict and k != 'fc.weight' and k != 'fc.bias'}
        missing_keys, unexpected_keys = self.model.load_state_dict(backbone_state_dict, strict=False)

        if missing_keys:
            logger.warning(f"缺少键: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"意外的键: {unexpected_keys}")

        logger.info(f"已加载 ResNet 骨干网络权重来自 {weights_path}，分类层保持随机初始化。")

    def forward(self, x):
        return self.model(x)

class ViTClassifier(nn.Module):
    def __init__(self, config: Config):
        super(ViTClassifier, self).__init__()
        self.config = config

        # 加载 ViT 模型
        self.model = timm.create_model(
            config.model_variant,
            pretrained=config.use_online_weight
        )

        # 获取 ViT 的分类头输入特征维度
        if hasattr(self.model, 'head'):
            in_features = self.model.head.in_features
            # 替换分类头
            self.model.head = nn.Linear(in_features, config.num_classes)
        elif hasattr(self.model, 'classifier'):
            in_features = self.model.classifier.in_features
            self.model.classifier = nn.Linear(in_features, config.num_classes)
        else:
            raise AttributeError(f"模型 {config.model_variant} 没有 'head' 或 'classifier' 属性。")

        # 初始化新的分类头
        self._init_weights()

        # 加载自定义权重（如果提供）
        if config.weights_path:
            self.load_weights(config.weights_path)

    def _init_weights(self):
        if hasattr(self.model, 'head') and isinstance(self.model.head, nn.Linear):
            nn.init.xavier_uniform_(self.model.head.weight)
            if self.model.head.bias is not None:
                nn.init.constant_(self.model.head.bias, 0)
        elif hasattr(self.model, 'classifier') and isinstance(self.model.classifier, nn.Linear):
            nn.init.xavier_uniform_(self.model.classifier.weight)
            if self.model.classifier.bias is not None:
                nn.init.constant_(self.model.classifier.bias, 0)

    def load_weights(self, weights_path: str):
        weights_file = Path(weights_path)
        if not weights_file.is_file():
            raise FileNotFoundError(f"权重文件未找到: {weights_path}")

        try:
            state_dict = torch.load(weights_path, map_location='cpu', weights_only=True)
        except TypeError:
            state_dict = torch.load(weights_path, map_location='cpu')
            logger.warning("当前 PyTorch 版本不支持 'weights_only' 参数。请考虑升级以消除 FutureWarning。")

        # 加载模型权重，跳过分类头
        model_state_dict = self.model.state_dict()
        backbone_state_dict = {k: v for k, v in state_dict.items() if k in model_state_dict and k not in ['head.weight', 'head.bias', 'classifier.weight', 'classifier.bias']}
        missing_keys, unexpected_keys = self.model.load_state_dict(backbone_state_dict, strict=False)

        if missing_keys:
            logger.warning(f"缺少键: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"意外的键: {unexpected_keys}")

        logger.info(f"已加载 ViT 骨干网络权重来自 {weights_path}，分类层保持随机初始化。")

    def forward(self, x):
        return self.model(x)
    
class ViTClassifierWithMAE(nn.Module):
    def __init__(self, config: Config):
        super(ViTClassifierWithMAE, self).__init__()
        self.config = config

        # 加载 ViT 模型
        self.model = timm.create_model(
            'vit_base_patch16_224',
            pretrained=config.use_online_weight
        )

        # 获取 ViT 的分类头输入特征维度
        if hasattr(self.model, 'head'):
            in_features = self.model.head.in_features
            # 替换分类头
            self.model.head = nn.Linear(in_features, config.num_classes)
        elif hasattr(self.model, 'classifier'):
            in_features = self.model.classifier.in_features
            self.model.classifier = nn.Linear(in_features, config.num_classes)
        else:
            raise AttributeError(f"模型 {config.model_variant} 没有 'head' 或 'classifier' 属性。")

        # 初始化新的分类头
        self._init_weights()

        # 加载自定义权重（如果提供）
        if config.weights_path:
            self.load_weights(config.weights_path)

    def _init_weights(self):
        if hasattr(self.model, 'head') and isinstance(self.model.head, nn.Linear):
            nn.init.xavier_uniform_(self.model.head.weight)
            if self.model.head.bias is not None:
                nn.init.constant_(self.model.head.bias, 0)
        elif hasattr(self.model, 'classifier') and isinstance(self.model.classifier, nn.Linear):
            nn.init.xavier_uniform_(self.model.classifier.weight)
            if self.model.classifier.bias is not None:
                nn.init.constant_(self.model.classifier.bias, 0)

    def load_weights(self, weights_path: str):
        weights_file = Path(weights_path)
        if not weights_file.is_file():
            raise FileNotFoundError(f"权重文件未找到: {weights_path}")

        try:
            state_dict = torch.load(weights_path, map_location='cpu', weights_only=True)
        except TypeError:
            state_dict = torch.load(weights_path, map_location='cpu')
            logger.warning("当前 PyTorch 版本不支持 'weights_only' 参数。请考虑升级以消除 FutureWarning。")

        # 加载模型权重，跳过分类头
        model_state_dict = self.model.state_dict()
        backbone_state_dict = {k: v for k, v in state_dict['model'].items() if k in model_state_dict and k not in ['head.weight', 'head.bias', 'classifier.weight', 'classifier.bias']}
        missing_keys, unexpected_keys = self.model.load_state_dict(backbone_state_dict, strict=False)

        if missing_keys:
            logger.warning(f"缺少键: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"意外的键: {unexpected_keys}")

        logger.info(f"已加载 ViT 骨干网络权重来自 {weights_path}，分类层保持随机初始化。")

    def forward(self, x):
        return self.model(x)

class SwinClassifier(nn.Module):
    def __init__(self, config: Config):
        super(SwinClassifier, self).__init__()
        self.config = config

        # 加载 Swin Transformer 模型
        self.model = timm.create_model(
            config.model_variant,
            pretrained=config.use_online_weight
        )

        # 新增分类头在模型输出特征后
        num_features = self.model.head.in_features
        self.model.head.fc = nn.Linear(num_features, config.num_classes)

        # 初始化新的分类头
        nn.init.xavier_uniform_(self.model.head.fc.weight)
        if self.model.head.fc.bias is not None:
            nn.init.constant_(self.model.head.fc.bias, 0)

        # 加载自定义权重（如果提供）
        if config.weights_path:
            self.load_weights(config.weights_path)

    def load_weights(self, weights_path: str):
        weights_file = Path(weights_path)
        if not weights_file.is_file():
            raise FileNotFoundError(f"权重文件未找到: {weights_path}")

        try:
            state_dict = torch.load(weights_path, map_location='cpu', weights_only=True)
        except TypeError:
            state_dict = torch.load(weights_path, map_location='cpu')
            logger.warning("当前 PyTorch 版本不支持 'weights_only' 参数。请考虑升级以消除 FutureWarning。")

        # 加载模型权重，跳过分类头
        model_state_dict = self.model.state_dict()
        backbone_state_dict = {k: v for k, v in state_dict.items() if k in model_state_dict and k not in ['head.fc.weight', 'head.fc.bias']}
        missing_keys, unexpected_keys = self.model.load_state_dict(backbone_state_dict, strict=False)

        if missing_keys:
            logger.warning(f"缺少键: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"意外的键: {unexpected_keys}")

        logger.info(f"已加载 Swin Transformer 骨干网络权重来自 {weights_path}，分类层保持随机初始化。")

    def forward(self, x):
        return self.model(x)
    
class SwinClassifierWithFPN(nn.Module):
    def __init__(self, config: Config):
        super(SwinClassifierWithFPN, self).__init__()
        self.config = config

        # 加载 Swin Transformer 模型，并设置为输出中间特征
        self.model = timm.create_model(
            'swin_base_patch4_window7_224',
            pretrained=config.use_online_weight,
            features_only=True,       # 返回中间特征
            out_indices=(0, 1, 2, 3)  # 提取四个阶段的特征
        )

        # 定义 FPN，输入通道需根据 Swin Transformer 的输出调整
        # 根据您提供的特征图形状，通道数为 [128, 256, 512, 1024]
        self.fpn = FPN(
            in_channels_list=[128, 256, 512, 1024],
            out_channels=128  # FPN 输出的统一通道数
        )

        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 分类头，使用融合后的特征进行分类
        self.classifier = nn.Linear(128, (config.num_classes - 1 if config.is_accumulative else config.num_classes))

        # 初始化分类头
        nn.init.xavier_uniform_(self.classifier.weight)
        if self.classifier.bias is not None:
            nn.init.constant_(self.classifier.bias, 0)

        # 加载自定义权重（如果提供）
        if config.weights_path:
            self.load_weights(config.weights_path)

    def load_weights(self, weights_path: str):
        weights_file = Path(weights_path)
        if not weights_file.is_file():
            raise FileNotFoundError(f"权重文件未找到: {weights_path}")

        try:
            state_dict = torch.load(weights_path, map_location='cpu')
        except Exception as e:
            raise RuntimeError(f"加载权重文件时出错: {e}")

        # 定义一个函数来仅转换 layers.{数字}. 的键名
        def rename_layers_keys(state_dict):
            new_state_dict = {}
            pattern = re.compile(r'layers\.(\d+)\.')
            for k, v in state_dict.items():
                new_k = pattern.sub(r'layers_\1.', k)
                new_state_dict[new_k] = v
            return new_state_dict

        # 转换键名
        state_dict = rename_layers_keys(state_dict)

        print(state_dict.keys())

        # 获取当前模型的骨干网络状态字典
        model_state_dict = self.model.state_dict()

        # 过滤出模型骨干的权重
        backbone_state_dict = {k: v for k, v in state_dict.items() if k in model_state_dict}

        # 加载骨干网络的权重
        missing_keys, unexpected_keys = self.model.load_state_dict(backbone_state_dict, strict=False)

        if missing_keys:
            logger.warning(f"缺少键: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"意外的键: {unexpected_keys}")

        logger.info(f"已加载 Swin Transformer 骨干网络权重来自 {weights_path}，FPN 和分类层保持随机初始化。")

    def forward(self, x):
        # 获取多个阶段的特征
        features = self.model(x)  # features 是一个列表，包含不同阶段的特征图

        # 确保特征图的通道维在第二维
        features = [feature.permute(0, 3, 1, 2) for feature in features]

        # 通过 FPN 融合特征
        fpn_features = self.fpn(features)
        fpn_features = fpn_features[-1:]

        pooled_features = []

        for f in fpn_features:
            pooled = self.global_avg_pool(f)
            pooled = pooled.view(pooled.size(0), -1)
            pooled_features.append(pooled)

        concatenated_features = torch.cat(pooled_features, dim=1)

        # 分类
        out = self.classifier(concatenated_features)

        return out

class CCTClassifier(nn.Module):
    def __init__(self, config: Config):
        super(CCTClassifier, self).__init__()
        self.config = config

        # 加载 CCT 模型
        self.model = timm.create_model(
            config.model_variant,
            pretrained=config.use_online_weight
        )

        # 获取 CCT 的分类头输入特征维度
        if hasattr(self.model, 'head'):
            in_features = self.model.head.in_features
            # 替换分类头
            self.model.head = nn.Linear(in_features, config.num_classes)
        elif hasattr(self.model, 'classifier'):
            in_features = self.model.classifier.in_features
            self.model.classifier = nn.Linear(in_features, config.num_classes)
        else:
            raise AttributeError(f"模型 {config.model_variant} 没有 'head' 或 'classifier' 属性。")

        # 初始化新的分类头
        self._init_weights()

        # 加载自定义权重（如果提供）
        if config.weights_path:
            self.load_weights(config.weights_path)

    def _init_weights(self):
        if hasattr(self.model, 'head') and isinstance(self.model.head, nn.Linear):
            nn.init.xavier_uniform_(self.model.head.weight)
            if self.model.head.bias is not None:
                nn.init.constant_(self.model.head.bias, 0)
        elif hasattr(self.model, 'classifier') and isinstance(self.model.classifier, nn.Linear):
            nn.init.xavier_uniform_(self.model.classifier.weight)
            if self.model.classifier.bias is not None:
                nn.init.constant_(self.model.classifier.bias, 0)

    def load_weights(self, weights_path: str):
        weights_file = Path(weights_path)
        if not weights_file.is_file():
            raise FileNotFoundError(f"权重文件未找到: {weights_path}")

        try:
            state_dict = torch.load(weights_path, map_location='cpu', weights_only=True)
        except TypeError:
            state_dict = torch.load(weights_path, map_location='cpu')
            logger.warning("当前 PyTorch 版本不支持 'weights_only' 参数。请考虑升级以消除 FutureWarning。")

        # 加载模型权重，跳过分类头
        model_state_dict = self.model.state_dict()
        backbone_state_dict = {k: v for k, v in state_dict.items() if k in model_state_dict and k not in ['head.weight', 'head.bias', 'classifier.weight', 'classifier.bias']}
        missing_keys, unexpected_keys = self.model.load_state_dict(backbone_state_dict, strict=False)

        if missing_keys:
            logger.warning(f"缺少键: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"意外的键: {unexpected_keys}")

        logger.info(f"已加载 CCT 骨干网络权重来自 {weights_path}，分类层保持随机初始化。")

    def forward(self, x):
        return self.model(x)
    
class TraditionalSwinClassifier(nn.Module):
    def __init__(self, config: Config):
        super(TraditionalSwinClassifier, self).__init__()
        
        # 获取所有支持的模型（ViT和Swin Transformer）
        supported_models = timm.list_models('*vit*') + timm.list_models('*swin*')
        
        # 检查模型是否存在
        if config.model_variant not in supported_models:
            raise ValueError(f"模型变体 {config.model_variant} 不存在于timm库中。请检查模型名称。")
        
        # 加载模型并去除分类头
        self.vit = self._get_model(config.model_variant, config.use_online_weight)
        
        # 获取模型的输出特征维度
        output_dim = self._get_model_output_dim(config.model_variant)
        
        # 分类层
        self.fc = nn.Linear(output_dim, config.num_classes)

        self.vit.head.drop = nn.Dropout(p=config.dropout_p, inplace=False)
        
        # 初始化权重
        self._init_weights()
        
        # 如果提供了本地权重路径，加载权重
        if config.weights_path:
            self.load_weights(config.weights_path)
    
    def _get_model(self, variant: str, pretrained: bool):
        """
        获取指定的模型，并移除分类头。
        
        Args:
            variant (str): 模型名称，例如'swin_base_patch4_window7_224'。
            pretrained (bool): 是否加载预训练权重。
        
        Returns:
            nn.Module: 去除分类头后的模型。
        """
        model = timm.create_model(variant, pretrained=pretrained)
        model.reset_classifier(0)  # 移除分类头
        return model
    
    def _get_model_output_dim(self, variant: str):
        """
        获取指定模型的输出特征维度。
        
        Args:
            variant (str): 模型名称。
        
        Returns:
            int: 输出特征维度。
        """
        model = timm.create_model(variant, pretrained=False)
        return model.num_features  # 所有支持的模型应该都有num_features属性
    
    def load_weights(self, weights_path: str):
        """
        从本地路径加载权重到模型中。
        
        Args:
            weights_path (str): 权重文件的本地路径。
        """
        state_dict = torch.load(weights_path, map_location='cpu')
        self.vit.load_state_dict(state_dict, strict=False)  # 允许部分权重加载
        print(f"已加载预训练权重来自 {weights_path}")
    
    def _init_weights(self):
        """
        初始化分类层的权重。
        """
        nn.init.xavier_uniform_(self.fc.weight)
        if self.fc.bias is not None:
            nn.init.constant_(self.fc.bias, 0)
    
    def forward(self, x):
        # 特征提取
        features = self.vit(x)  # [batch, C]
        
        # 分类层
        out = self.fc(features)  # [batch, num_classes]
        
        return out
    
class NFNetClassifier(nn.Module):
    def __init__(self, config: Config):
        super(NFNetClassifier, self).__init__()
        self.config = config

        # 加载 NFNet 模型（例如 nfnet_f7）
        self.model = timm.create_model(
            config.model_variant,  # 例如 "nfnet_f7"
            pretrained=config.use_online_weight
        )

        in_features = self.model.head.fc.in_features
        # 替换分类头
        self.model.head.fc = nn.Linear(in_features, config.num_classes)

        # 初始化新的分类头
        self._init_weights()

        # 加载自定义权重（如果提供）
        if config.weights_path:
            self.load_weights(config.weights_path)

    def _init_weights(self):
        if isinstance(self.model.head.fc, nn.Linear):
            nn.init.xavier_uniform_(self.model.head.fc.weight)
            if self.model.head.fc.bias is not None:
                nn.init.constant_(self.model.head.fc.bias, 0)

    def load_weights(self, weights_path: str):
        weights_file = Path(weights_path)
        if not weights_file.is_file():
            raise FileNotFoundError(f"权重文件未找到: {weights_path}")
        try:
            # 尝试使用 weights_only=True（适用于 PyTorch 2.0+）
            state_dict = torch.load(weights_path, map_location='cpu', weights_only=True)
        except TypeError:
            state_dict = torch.load(weights_path, map_location='cpu')
            logger.warning("当前 PyTorch 版本不支持 'weights_only' 参数。请考虑升级以消除 FutureWarning。")
        # 加载模型权重时跳过分类头
        model_state_dict = self.model.state_dict()
        backbone_state_dict = {
            k: v for k, v in state_dict.items()
            if k in model_state_dict and k not in ['fc.weight', 'fc.bias']
        }
        missing_keys, unexpected_keys = self.model.load_state_dict(backbone_state_dict, strict=False)
        if missing_keys:
            logger.warning(f"缺少键: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"意外的键: {unexpected_keys}")
        logger.info(f"已加载 NFNet 骨干网络权重来自 {weights_path}，分类层保持随机初始化。")

    def forward(self, x):
        return self.model(x)

class SwinTransformerWithBiFPN(nn.Module):
    def __init__(self, config: Config):
        super(SwinTransformerWithBiFPN, self).__init__()
        self.config = config

        # 加载 Swin Transformer 模型，并设置为输出中间特征
        self.model = timm.create_model(
            'swin_base_patch4_window7_224',
            pretrained=config.use_online_weight,
            features_only=True,       # 返回中间特征
            out_indices=(0, 1, 2, 3)  # 提取四个阶段的特征
        )

        # 使用BiFPN替代FPN，输入通道与Swin Transformer的输出保持一致
        self.bifpn = BiFPN(
            in_channels_list=[128, 256, 512, 1024],
            out_channels=128,  # 输出统一通道数
            num_repeats=2      # BiFPN重复次数
        )

        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 分类头，使用融合后的特征进行分类
        self.classifier = nn.Linear(128 * len(self.bifpn.bifpn_layers[-1]['bu_convs']) + 128, 
                                   (config.num_classes - 1 if config.is_accumulative else config.num_classes))

        # 初始化分类头
        nn.init.xavier_uniform_(self.classifier.weight)
        if self.classifier.bias is not None:
            nn.init.constant_(self.classifier.bias, 0)

        # 加载自定义权重（如果提供）
        if config.weights_path:
            self.load_weights(config.weights_path)

    def load_weights(self, weights_path: str):
        weights_file = Path(weights_path)
        if not weights_file.is_file():
            raise FileNotFoundError(f"权重文件未找到: {weights_path}")

        try:
            state_dict = torch.load(weights_path, map_location='cpu')
        except Exception as e:
            raise RuntimeError(f"加载权重文件时出错: {e}")

        # 定义一个函数来仅转换 layers.{数字}. 的键名
        def rename_layers_keys(state_dict):
            new_state_dict = {}
            pattern = re.compile(r'layers\.(\d+)\.')
            for k, v in state_dict.items():
                new_k = pattern.sub(r'layers_\1.', k)
                new_state_dict[new_k] = v
            return new_state_dict

        # 转换键名
        state_dict = rename_layers_keys(state_dict)

        # 获取当前模型的骨干网络状态字典
        model_state_dict = self.model.state_dict()

        # 过滤出模型骨干的权重
        backbone_state_dict = {k: v for k, v in state_dict.items() if k in model_state_dict}

        # 加载骨干网络的权重
        missing_keys, unexpected_keys = self.model.load_state_dict(backbone_state_dict, strict=False)

        if missing_keys:
            logger.warning(f"缺少键: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"意外的键: {unexpected_keys}")

        logger.info(f"已加载 Swin Transformer 骨干网络权重来自 {weights_path}，BiFPN 和分类层保持随机初始化。")

    def forward(self, x):
        # 获取多个阶段的特征
        features = self.model(x)  # features 是一个列表，包含不同阶段的特征图

        # 确保特征图的通道维在第二维
        features = [feature.permute(0, 3, 1, 2) for feature in features]

        # 通过 BiFPN 融合特征
        bifpn_features = self.bifpn(features)

        pooled_features = []

        for f in bifpn_features:
            pooled = self.global_avg_pool(f)
            pooled = pooled.view(pooled.size(0), -1)
            pooled_features.append(pooled)

        # 连接所有特征
        concatenated_features = torch.cat(pooled_features, dim=1)

        # 分类
        out = self.classifier(concatenated_features)

        return out
#专门用于读取 KL0/KL4model的权重
class SwinTransformerWithBiFPN1(nn.Module):
    def __init__(self, config: Config,weights_path):
        super(SwinTransformerWithBiFPN1, self).__init__()
        self.config = config

        # 加载 Swin Transformer 模型，并设置为输出中间特征
        self.model = timm.create_model(
            'swin_base_patch4_window7_224',
            pretrained=config.use_online_weight,
            features_only=True,       # 返回中间特征
            out_indices=(0, 1, 2, 3)  # 提取四个阶段的特征
        )

        # 使用BiFPN替代FPN，输入通道与Swin Transformer的输出保持一致
        self.bifpn = BiFPN(
            in_channels_list=[128, 256, 512, 1024],
            out_channels=128,  # 输出统一通道数
            num_repeats=2      # BiFPN重复次数
        )

        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # # 分类头，使用融合后的特征进行分类
        # self.classifier = nn.Linear(128 * len(self.bifpn.bifpn_layers[-1]['bu_convs']) + 128, 
        #                            (config.num_classes - 1 if config.is_accumulative else config.num_classes))

        # # 初始化分类头
        # nn.init.xavier_uniform_(self.classifier.weight)
        # if self.classifier.bias is not None:
        #     nn.init.constant_(self.classifier.bias, 0)

        # 加载自定义权重（如果提供）
        if weights_path:
            self.load_weights(weights_path)

    def load_weights(self, weights_path: str):
        weights_file = Path(weights_path)
        if not weights_file.is_file():
            raise FileNotFoundError(f"权重文件未找到: {weights_path}")

        try:
            state_dict = torch.load(weights_path, map_location='cpu')
        except Exception as e:
            raise RuntimeError(f"加载权重文件时出错: {e}")

        # # 步骤1：恢复layers.→layers_的键名转换，兼容Swin骨干权重
        # def rename_layers_keys(state_dict):
        #     new_state_dict = {}
        #     pattern = re.compile(r'layers\.(\d+)\.')
        #     for k, v in state_dict.items():
        #         new_k = pattern.sub(r'layers_\1.', k)
        #         new_state_dict[new_k] = v
        #     return new_state_dict
        
        # state_dict = rename_layers_keys(state_dict)

        # 步骤2：排除分类头权重（保留你的核心逻辑，避免尺寸不匹配）
        non_classifier_state_dict = {}
        for k, v in state_dict.items():
            if not k.startswith('classifier.'):
                non_classifier_state_dict[k] = v

        # 步骤3：裁剪权重键的`model.`前缀（核心：解决键不匹配）
        # 处理后：model.patch_embed.xxx → patch_embed.xxx（匹配self.model）
        # 处理后：bifpn.xxx → 保留不变（匹配self.bifpn，因self.state_dict()包含bifpn.xxx）
        def remove_model_prefix(state_dict):
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith('model.'):
                    # 裁剪`model.`前缀（长度为6），得到无前缀键
                    new_k = k[len('model.'):]
                    new_state_dict[new_k] = v
                else:
                    # BiFPN的键（bifpn.xxx）直接保留，无需修改
                    new_state_dict[k] = v
            return new_state_dict
        
        processed_state_dict = non_classifier_state_dict

        # 步骤4：利用self.state_dict()的完整性，过滤有效权重（包含Swin+BiFPN）
        # self.state_dict()包含：model.xxx（无）、patch_embed.xxx、layers_0.xxx、bifpn.xxx
        valid_state_dict = {k: v for k, v in processed_state_dict.items() if k in self.state_dict()}

        # 步骤5：直接加载到整个模型self，一次性加载Swin骨干+BiFPN权重（核心优化）
        # 因self.state_dict()包含BiFPN，valid_state_dict中的bifpn.xxx会被自动匹配加载
        missing_keys, unexpected_keys = self.load_state_dict(valid_state_dict, strict=False)

        # 优化日志：区分Swin骨干和BiFPN层的缺失键，方便排查
        missing_swin_keys = [k for k in missing_keys if not k.startswith('bifpn.')]
        missing_bifpn_keys = [k for k in missing_keys if k.startswith('bifpn.')]

        if missing_swin_keys:
            logger.warning(f"Swin骨干网络缺少 {len(missing_swin_keys)} 个键，前10个：{missing_swin_keys[:10]}")
        if missing_bifpn_keys:
            logger.warning(f"BiFPN层缺少 {len(missing_bifpn_keys)} 个键，前10个：{missing_bifpn_keys[:10]}")
        if unexpected_keys:
            logger.warning(f"意外键（非模型参数）：{unexpected_keys[:10]}")

        # 验证BiFPN权重是否加载成功（可选，用于排查）
        bifpn_loaded_keys = [k for k in valid_state_dict.keys() if k.startswith('bifpn.')]
        if bifpn_loaded_keys:
            logger.info(f"成功匹配 {len(bifpn_loaded_keys)} 个BiFPN层权重，前5个：{bifpn_loaded_keys[:5]}")
        else:
            logger.warning("未匹配到任何BiFPN层权重，BiFPN将保持随机初始化")

        logger.info(f"已成功加载 Swin Transformer 骨干网络 + BiFPN 权重来自 {weights_path}")

    def forward(self, x):
        # 获取多个阶段的特征
        features = self.model(x)  # features 是一个列表，包含不同阶段的特征图

        # 确保特征图的通道维在第二维
        features = [feature.permute(0, 3, 1, 2) for feature in features]

        # 通过 BiFPN 融合特征
        bifpn_features = self.bifpn(features)

        pooled_features = []

        for f in bifpn_features:
            pooled = self.global_avg_pool(f)
            pooled = pooled.view(pooled.size(0), -1)
            pooled_features.append(pooled)

        # 连接所有特征
        concatenated_features = torch.cat(pooled_features, dim=1)

        return concatenated_features


"""============Swin_3level_feature================"""
class SwinTransformerWithBiFPN_3level(nn.Module):
    def __init__(self, config: Config):
        super(SwinTransformerWithBiFPN_3level, self).__init__()
        self.config = config

        # 加载 Swin Transformer 模型，并设置为输出中间特征
        self.model = timm.create_model(
            'swin_base_patch4_window7_224',
            pretrained=config.use_online_weight,
            features_only=True,       # 返回中间特征
            out_indices=(0, 1, 2)  # 提取四个阶段的特征
        )

        # 使用BiFPN替代FPN，输入通道与Swin Transformer的输出保持一致
        self.bifpn = BiFPN(
            in_channels_list=[128, 256, 512],
            out_channels=128,  # 输出统一通道数
            num_repeats=2      # BiFPN重复次数
        )

        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 分类头，使用融合后的特征进行分类
        self.classifier = nn.Linear(128 * len(self.bifpn.bifpn_layers[-1]['bu_convs'])+128 , 
                                   (config.num_classes - 1 if config.is_accumulative else config.num_classes))

        # 初始化分类头
        nn.init.xavier_uniform_(self.classifier.weight)
        if self.classifier.bias is not None:
            nn.init.constant_(self.classifier.bias, 0)

        # 加载自定义权重（如果提供）
        if config.weights_path:
            self.load_weights(config.weights_path)

    def load_weights(self, weights_path: str):
        weights_file = Path(weights_path)
        if not weights_file.is_file():
            raise FileNotFoundError(f"权重文件未找到: {weights_path}")

        try:
            state_dict = torch.load(weights_path, map_location='cpu')
        except Exception as e:
            raise RuntimeError(f"加载权重文件时出错: {e}")

        # 定义一个函数来仅转换 layers.{数字}. 的键名
        def rename_layers_keys(state_dict):
            new_state_dict = {}
            pattern = re.compile(r'layers\.(\d+)\.')
            for k, v in state_dict.items():
                new_k = pattern.sub(r'layers_\1.', k)
                new_state_dict[new_k] = v
            return new_state_dict

        # 转换键名
        state_dict = rename_layers_keys(state_dict)

        # 获取当前模型的骨干网络状态字典
        model_state_dict = self.model.state_dict()

        # 过滤出模型骨干的权重
        backbone_state_dict = {k: v for k, v in state_dict.items() if k in model_state_dict}

        # 加载骨干网络的权重
        missing_keys, unexpected_keys = self.model.load_state_dict(backbone_state_dict, strict=False)

        if missing_keys:
            logger.warning(f"缺少键: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"意外的键: {unexpected_keys}")

        logger.info(f"已加载 Swin Transformer 骨干网络权重来自 {weights_path}，BiFPN 和分类层保持随机初始化。")

    def forward(self, x):
        # 获取多个阶段的特征
        features = self.model(x)  # features 是一个列表，包含不同阶段的特征图

        # 确保特征图的通道维在第二维
        features = [feature.permute(0, 3, 1, 2) for feature in features]

        # 通过 BiFPN 融合特征
        bifpn_features = self.bifpn(features)

        pooled_features = []

        for f in bifpn_features:
            pooled = self.global_avg_pool(f)
            pooled = pooled.view(pooled.size(0), -1)
            pooled_features.append(pooled)

        # 连接所有特征
        concatenated_features = torch.cat(pooled_features, dim=1)

        # 分类
        out = self.classifier(concatenated_features)

        return out

# 跟训练时所用的 在读取权重上有些许不同
class SwinTransformerWithBiFPN_3level2(nn.Module):
    def __init__(self, config: Config,weights_path2):
        super(SwinTransformerWithBiFPN_3level2, self).__init__()
        self.model=SwinTransformerWithBiFPN_3level(config)
        if weights_path2:
            self.load_weights(weights_path2)
    def load_weights(self, weights_path: str):
        weights_file = Path(weights_path)
        if not weights_file.is_file():
            raise FileNotFoundError(f"权重文件未找到: {weights_path}")

        try:
            state_dict = torch.load(weights_path, map_location='cpu')
        except Exception as e:
            raise RuntimeError(f"加载权重文件时出错: {e}")
        # print(f"statedict:{state_dict}")

        # 定义一个函数来仅转换 layers.{数字}. 的键名
        # def rename_layers_keys(state_dict):
        #     new_state_dict = {}
        #     pattern = re.compile(r'layers\.(\d+)\.')
        #     for k, v in state_dict.items():
        #         new_k = pattern.sub(r'layers_\1.', k)
        #         new_state_dict[new_k] = v
        #     return new_state_dict

        # 转换键名
        # state_dict = rename_layers_keys(state_dict)
        # ========== 核心修改：移除键的 model. 前缀 ==========
        def remove_model_prefix(state_dict):
            new_state_dict = {}
            for k, v in state_dict.items():
                # 如果键以 model. 开头，去掉前缀
                if k.startswith('model.'):
                    new_k = k[len('model.'):]  # 裁剪掉 model. 前缀
                else:
                    new_k = k
                new_state_dict[new_k] = v
            return new_state_dict
        
        state_dict = remove_model_prefix(state_dict)
        """Cry20260113"""
        # 只保留非 classifier 开头的键，避免尺寸不匹配
        backbone_state_dict = {}
        for k, v in state_dict.items():
            if not k.startswith('classifier.'):  # 排除分类头的所有参数
                backbone_state_dict[k] = v
        """============"""

        # 获取当前模型的骨干网络状态字典
        model_state_dict = self.model.state_dict()

        # 过滤出模型骨干的权重
        backbone_state_dict = {k: v for k, v in backbone_state_dict.items() if k in model_state_dict}

        # 加载骨干网络的权重
        missing_keys, unexpected_keys = self.model.load_state_dict(backbone_state_dict, strict=False)

        if missing_keys:
            logger.warning(f"缺少键: {missing_keys[:10]}")
        if unexpected_keys:
            logger.warning(f"意外的键: {unexpected_keys[:10]}")

        logger.info(f"已加载 Swin Transformer BiFPN权重来自 {weights_path}")
    def forward(self,x):
        return self.model(x)
"""============Swin4model_LNN================"""
from ncps.torch import CfC, LTC
from ncps.wirings import AutoNCP
import torch.nn.functional as F
class LNN_layer(nn.Module):
    def __init__(
        self,
        feature_channels,
        hidden_size,
        embedding_size,
        ncp_type="CfC",
        # exp_dir=None,
    ):
        super().__init__()
        self.feature_channels = feature_channels
        self.hidden_size = hidden_size
        self.embedding_size = embedding_size
        self.sequence_length = len(feature_channels)

        # self.feature_proj = nn.ModuleList([
        #     nn.Conv2d(ch, hidden_size, kernel_size=1) for ch in feature_channels
        # ]) #20260112:虽然不用调整通道维大小 但该卷积层可先暂时保存

        # 只有批次维和通道维，没有空间维度 所以改1x1卷积为mlp
        self.feature_proj=nn.ModuleList([
            nn.Linear(ch,hidden_size) for ch in feature_channels
        ])
        self._init_feature_proj()

        self.wiring = AutoNCP(hidden_size, embedding_size)

        if ncp_type == "CfC":
            self.rnn = CfC(hidden_size, self.wiring, batch_first=True)
        elif ncp_type == "LTC":
            self.rnn = LTC(hidden_size, self.wiring, batch_first=True)
        else:
            raise ValueError("Unsupported ncp_type. Choose 'CfC' or 'LTC'")

        # if exp_dir is not None:
        #     self.make_wiring_diagram(path=exp_dir, layout="kamada")
    def _init_feature_proj(self):
        """专门初始化feature_proj中的MLP层（Linear）"""
        for linear_layer in self.feature_proj:
            # 1. 权重初始化：He均匀初始化（适配ReLU激活）
            # 参数说明：
            # - a=0: ReLU的负斜率为0（普通ReLU），如果用LeakyReLU需设置对应斜率
            # - mode='fan_out': 推荐的模式，适配卷积/线性层的维度逻辑
            # - nonlinearity='relu': 指定激活函数为ReLU
            nn.init.xavier_uniform_(
                linear_layer.weight,
            )
            # 2. 偏置初始化：默认初始化为0（稳定且通用）
            if linear_layer.bias is not None:
                nn.init.constant_(linear_layer.bias, 0.0)
    
    def forward(self, features):
        """
        Cry20260112
        features: List[Tensor], each (B, C_i), expected order: [model04,model03,model02,model01]
        returns: embeddings (B, embedding_size, H0, W0) aligned to features[0]
        问题:经过液体层后是要直接输出分类概率 还是输出特征 再接一个分类器

        """
        """
        features: List[Tensor], each (B, C_i, H_i, W_i), expected order: [hd5, h4, h3, h2, h1]
        returns: embeddings (B, embedding_size, H0, W0) aligned to features[0]
        """
        # assert isinstance(features, (list, tuple)) and len(features) > 0
        # B0, _, H0, W0 = features[0].shape
        tokens = [F.relu(p(f)) for p, f in zip(self.feature_proj, features)]
        # 2. stack as time sequence
        x = torch.stack(tokens, dim=1)   # [B, T, hidden_dim]
        out,_=self.rnn(x)
        return out

# No MLP in LNN_layer
class LNN_layer1(nn.Module):
    def __init__(
        self,
        feature_channels,
        hidden_size,
        embedding_size,
        ncp_type="CfC",
        # exp_dir=None,
    ):
        super().__init__()
        self.feature_channels = feature_channels
        self.hidden_size = hidden_size
        self.embedding_size = embedding_size
        self.sequence_length = len(feature_channels)

        # self.feature_proj = nn.ModuleList([
        #     nn.Conv2d(ch, hidden_size, kernel_size=1) for ch in feature_channels
        # ]) #20260112:虽然不用调整通道维大小 但该卷积层可先暂时保存

        # 只有批次维和通道维，没有空间维度 所以改1x1卷积为mlp
        # self.feature_proj=nn.ModuleList([
        #     nn.Linear(ch,hidden_size) for ch in feature_channels
        # ])

        self.wiring = AutoNCP(hidden_size, embedding_size)

        if ncp_type == "CfC":
            self.rnn = CfC(hidden_size, self.wiring, batch_first=True)
        elif ncp_type == "LTC":
            self.rnn = LTC(hidden_size, self.wiring, batch_first=True)
        else:
            raise ValueError("Unsupported ncp_type. Choose 'CfC' or 'LTC'")

        # if exp_dir is not None:
        #     self.make_wiring_diagram(path=exp_dir, layout="kamada")
    
    def forward(self, features):
        """
        Cry20260112
        features: List[Tensor], each (B, C_i), expected order: [model04,model03,model02,model01]
        returns: embeddings (B, embedding_size, H0, W0) aligned to features[0]
        问题:经过液体层后是要直接输出分类概率 还是输出特征 再接一个分类器

        """
        """
        features: List[Tensor], each (B, C_i, H_i, W_i), expected order: [hd5, h4, h3, h2, h1]
        returns: embeddings (B, embedding_size, H0, W0) aligned to features[0]
        """
        assert isinstance(features, (list, tuple)) and len(features) > 0
        # B0, _, H0, W0 = features[0].shape

        h_t = None
        out_list=[]
        for i,feat in enumerate(features):
            proj = feat
            B, hidden_dim = proj.shape
            # 步骤2：补充seq_len=1的维度，将2维 (B, hidden_size) → 3维 (B, 1, hidden_size)
            # 关键：满足CFC（batch_first=True）的输入维度要求
            proj = proj.unsqueeze(1)  # 新增维度在索引1（seq_len维度）

            if h_t is None:
                h_t=torch.zeros((B,self.hidden_size),device=proj.device,dtype=proj.dtype)
            out,h_t=self.rnn(proj,h_t) #输入有要求必须要一个sequence吗 这里可能会报错
            # 步骤5：压缩多余的seq_len=1维度，将3维 (B, 1, embedding_size) → 2维 (B, embedding_size)
            # 避免out_list中存储冗余维度，方便后续使用
            out = out.squeeze(1)  # 删除索引1的维度
            out_list.append(out) 
        return out_list
# Cry20260112：这里只是用了SwinTransformer_BiFPN feature_indices=(0,1,2)的情况 如果用了feature_indices=(0,1,2,3)即SwinTransformer_BiFPN的完整模型 需要修改了一下LNN的输入 可能内部结构也需要做适当修改
class Swin4model_LNN(nn.Module):
    def __init__(self, config: Config):
        super(Swin4model_LNN, self).__init__()
        self.config = config

        # 加载 Swin Transformer 模型，并设置为输出中间特征
        self.model_04 = SwinTransformerWithBiFPN1(config,config.weights_paths_04)
        self.model_03=SwinTransformerWithBiFPN1(config,config.weights_paths_03)
        self.model_02=SwinTransformerWithBiFPN1(config,config.weights_paths_02)
        self.model_01=SwinTransformerWithBiFPN1(config,config.weights_paths_01)

        # # 加载自定义权重（如果提供）
        # if config.weights_paths:
        #     self.load_weights(config.weights_paths)
        #去掉model的分类头，并且require_grad=False
        # 逐个冻结模型参数，关闭梯度计算
        # 冻结 model_04
        for param in self.model_04.parameters():
            param.requires_grad = False

        # 冻结 model_03
        for param in self.model_03.parameters():
            param.requires_grad = False

        # 冻结 model_02
        for param in self.model_02.parameters():
            param.requires_grad = False

        # 冻结 model_01
        for param in self.model_01.parameters():
            param.requires_grad = False
        
        """接下来定义LNN层"""
        #方案1:直接用LNN层输出分类概率，以最终一次输出的分类概率为最终结果 即model01输入的feature对应的结果
        self.embedding_size=config.num_classes - 1 if config.is_accumulative else config.num_classes
        self.LNN=LNN_layer(
            feature_channels=[512,512,512,512],
            hidden_size=256,
            embedding_size=self.embedding_size,
            ncp_type="CfC",
        )

    def forward(self, x):
        # 获取多个阶段的特征
        features01 = self.model_01(x)  # features 是一个列表，包含不同阶段的特征图
        features02=self.model_02(x)
        features03=self.model_03(x)
        features04=self.model_04(x)
        #out 会有四个输出 对应features04到features01 经过LNN后的输出 LNN就像是一个RNN一样 一个输入会对应一个输出
        out = self.LNN([features01,features02,features03,features04])
        return out[-1]
        
"""============Swin4model_LNN_LNN输出特征而不是输出概率================"""
#20260113: 参照上一个类进行修改
#Cry20260112:目前只是将流程跑通 LNN的内部结构可以再进一步进行调整
class Swin4model_LNN2(nn.Module):
    def __init__(self, config: Config):
        super(Swin4model_LNN2, self).__init__()
        self.config = config

        # 加载 Swin Transformer 模型，并设置为输出中间特征
        self.model_04 = SwinTransformerWithBiFPN_3level2(config,config.weights_paths_04)
        self.model_03=SwinTransformerWithBiFPN_3level2(config,config.weights_paths_03)
        self.model_02=SwinTransformerWithBiFPN_3level2(config,config.weights_paths_02)
        self.model_01=SwinTransformerWithBiFPN_3level2(config,config.weights_paths_01)

        # # 加载自定义权重（如果提供）
        # if config.weights_paths:
        #     self.load_weights(config.weights_paths)
        #去掉model的分类头，并且require_grad=False
        # 逐个冻结模型参数，关闭梯度计算
        # 冻结 model_04
        for param in self.model_04.parameters():
            param.requires_grad = False

        # 冻结 model_03
        for param in self.model_03.parameters():
            param.requires_grad = False

        # 冻结 model_02
        for param in self.model_02.parameters():
            param.requires_grad = False

        # 冻结 model_01
        for param in self.model_01.parameters():
            param.requires_grad = False
        
        """接下来定义LNN层"""
        #方案1:直接用LNN层输出分类概率，以最终一次输出的分类概率为最终结果 即model01输入的feature对应的结果
        self.embedding_size=128
        self.LNN=LNN_layer(
            feature_channels=[384,384,384,384],
            hidden_size=384,
            embedding_size=self.embedding_size,
            ncp_type="CfC",
        )
        # 分类头，使用融合后的特征进行分类
        """Cry20260112:LNN输出可以选择4个stage concat起来再经过classifier 也可以直接用最后一个阶段features01输入LNN的输出的输出经过classier"""
        self.classifier = nn.Linear(128*4 , 
                                   (config.num_classes - 1 if config.is_accumulative else config.num_classes))

        # 初始化分类头
        nn.init.xavier_uniform_(self.classifier.weight)
        if self.classifier.bias is not None:
            nn.init.constant_(self.classifier.bias, 0)
    
    def extract_bifpn_features(self,model,x):
        features = model.model.model(x)
        features = [feature.permute(0, 3, 1, 2) for feature in features]
        bifpn_features = model.model.bifpn(features)
        pooled_features = []

        for f in bifpn_features:
            pooled = model.model.global_avg_pool(f)
            pooled = pooled.view(pooled.size(0), -1)
            pooled_features.append(pooled)

        # 连接所有特征
        concatenated_features = torch.cat(pooled_features, dim=1)
        return concatenated_features

    def forward(self, x):
        # 获取多个阶段的特征
        features01 = self.extract_bifpn_features(self.model_01,x)  # features 是一个列表，包含不同阶段的特征图
        features02=self.extract_bifpn_features(self.model_02,x)
        features03=self.extract_bifpn_features(self.model_03,x)
        features04=self.extract_bifpn_features(self.model_04,x)
        lnn_features = self.LNN([features04,features03,features02,features01])
        # dim=1：沿着特征维度拼接，得到(B, 128*4)
        concatenated_lnn_features = torch.cat(lnn_features, dim=1)
        out=self.classifier(concatenated_lnn_features)
        return out

"""============Swin4model_LNN_LNN双向LNN特征融合================"""
class Swin4model_LNN3(nn.Module):
    def __init__(self, config: Config):
        super(Swin4model_LNN3, self).__init__()
        self.config = config

        # 加载 Swin Transformer 模型，并设置为输出中间特征
        self.model_04 = SwinTransformerWithBiFPN1(config,config.weights_paths_04)
        self.model_03=SwinTransformerWithBiFPN1(config,config.weights_paths_03)
        self.model_02=SwinTransformerWithBiFPN1(config,config.weights_paths_02)
        self.model_01=SwinTransformerWithBiFPN1(config,config.weights_paths_01)

        # # 加载自定义权重（如果提供）
        # if config.weights_paths:
        #     self.load_weights(config.weights_paths)
        #去掉model的分类头，并且require_grad=False
        # 逐个冻结模型参数，关闭梯度计算
        # 冻结 model_04
        for param in self.model_04.parameters():
            param.requires_grad = False

        # 冻结 model_03
        for param in self.model_03.parameters():
            param.requires_grad = False

        # 冻结 model_02
        for param in self.model_02.parameters():
            param.requires_grad = False

        # 冻结 model_01
        for param in self.model_01.parameters():
            param.requires_grad = False
        
        """接下来定义LNN层"""
        #方案1:直接用LNN层输出分类概率，以最终一次输出的分类概率为最终结果 即model01输入的feature对应的结果
        self.embedding_size=config.embedding_size
        self.LNN=LNN_layer(
            feature_channels=[512,512,512,512],
            hidden_size=config.hidden_size,
            embedding_size=self.embedding_size,
            ncp_type="CfC",
        )
        #原来设置的embeddingsize是128 LNN2输出的embeddingsize也是128 LNN2 hiddensize=256
        self.LNN2=LNN_layer(
            feature_channels=[self.embedding_size,self.embedding_size,self.embedding_size,self.embedding_size],
            hidden_size=self.embedding_size*2,
            embedding_size=self.embedding_size,
            ncp_type='CfC',
        )
        # 分类头，使用融合后的特征进行分类
        """Cry20260112:LNN输出可以选择4个stage concat起来再经过classifier 也可以直接用最后一个阶段features01输入LNN的输出的输出经过classier"""
        self.classifier = nn.Linear(self.embedding_size*4 , 
                                   (config.num_classes - 1 if config.is_accumulative else config.num_classes))

        # 初始化分类头
        nn.init.xavier_uniform_(self.classifier.weight)
        if self.classifier.bias is not None:
            nn.init.constant_(self.classifier.bias, 0)

    def forward(self, x):
        # 获取多个阶段的特征
        features01 = self.model_01(x)  # features 是一个列表，包含不同阶段的特征图
        features02=self.model_02(x)
        features03=self.model_03(x)
        features04=self.model_04(x)
        lnn_features = self.LNN([features04,features03,features02,features01])
        lnn_features2=self.LNN2([lnn_features[3],lnn_features[2],lnn_features[1],lnn_features[0]])
        # dim=1：沿着特征维度拼接，得到(B, 128*4)
        concatenated_lnn_features = torch.cat(lnn_features2, dim=1)
        out=self.classifier(concatenated_lnn_features)
        return out

"""================纯粹LNN:最贴合动态演化思想=================""" 
# 必须配合is_accumulative=True使用
class Swin4model_LNN4(nn.Module):
    def __init__(self, config: Config):
        super(Swin4model_LNN4, self).__init__()
        self.config = config

        # 加载 Swin Transformer 模型，并设置为输出中间特征
        self.model_04 = SwinTransformerWithBiFPN1(config,config.weights_paths_04)
        self.model_03=SwinTransformerWithBiFPN1(config,config.weights_paths_03)
        self.model_02=SwinTransformerWithBiFPN1(config,config.weights_paths_02)
        self.model_01=SwinTransformerWithBiFPN1(config,config.weights_paths_01)

        # # 加载自定义权重（如果提供）
        # if config.weights_paths:
        #     self.load_weights(config.weights_paths)
        #去掉model的分类头，并且require_grad=False
        # 逐个冻结模型参数，关闭梯度计算
        # 冻结 model_04
        for param in self.model_04.parameters():
            param.requires_grad = False

        # 冻结 model_03
        for param in self.model_03.parameters():
            param.requires_grad = False

        # 冻结 model_02
        for param in self.model_02.parameters():
            param.requires_grad = False

        # 冻结 model_01
        for param in self.model_01.parameters():
            param.requires_grad = False
        
        """接下来定义LNN层"""
        #方案1:直接用LNN层输出分类概率，以最终一次输出的分类概率为最终结果 即model01输入的feature对应的结果
        self.embedding_size=1
        self.LNN=LNN_layer(
            feature_channels=[512,512,512,512],
            hidden_size=512,
            embedding_size=self.embedding_size,
            ncp_type="CfC",
        )

    def forward(self, x):
        # 获取多个阶段的特征
        features01 = self.model_01(x)  # features 是一个列表，包含不同阶段的特征图
        features02=self.model_02(x)
        features03=self.model_03(x)
        features04=self.model_04(x)
        #out 会有四个输出 对应features04到features01 经过LNN后的输出 LNN就像是一个RNN一样 一个输入会对应一个输出
        out = self.LNN([features01,features02,features03,features04])
        outputs = torch.cat(torch.unbind(out, dim=1), dim=1)
        return outputs
             
# 必须配合is_accumulative=True使用
class Swin4model(nn.Module):
    def __init__(self, config: Config):
        super(Swin4model, self).__init__()
        self.config = config

        # 加载 Swin Transformer 模型，并设置为输出中间特征
        self.model_04 = SwinTransformerWithBiFPN1(config,config.weights_paths_04)
        self.model_03=SwinTransformerWithBiFPN1(config,config.weights_paths_03)
        self.model_02=SwinTransformerWithBiFPN1(config,config.weights_paths_02)
        self.model_01=SwinTransformerWithBiFPN1(config,config.weights_paths_01)

        # # 加载自定义权重（如果提供）
        # if config.weights_paths:
        #     self.load_weights(config.weights_paths)
        #去掉model的分类头，并且require_grad=False
        # 逐个冻结模型参数，关闭梯度计算
        # 冻结 model_04
        for param in self.model_04.parameters():
            param.requires_grad = False

        # 冻结 model_03
        for param in self.model_03.parameters():
            param.requires_grad = False

        # 冻结 model_02
        for param in self.model_02.parameters():
            param.requires_grad = False

        # 冻结 model_01
        for param in self.model_01.parameters():
            param.requires_grad = False
        
        self.classifier = nn.Linear(2048, 
                                   (config.num_classes - 1 if config.is_accumulative else config.num_classes))

        # 初始化分类头
        nn.init.xavier_uniform_(self.classifier.weight)
        if self.classifier.bias is not None:
            nn.init.constant_(self.classifier.bias, 0)
    def forward(self, x):
        # 获取多个阶段的特征
        features01 = self.model_01(x)  # features 是一个列表，包含不同阶段的特征图
        features02=self.model_02(x)
        features03=self.model_03(x)
        features04=self.model_04(x)
        #out 会有四个输出 对应features01到features04 经过LNN后的输出 LNN就像是一个RNN一样 一个输入会对应一个输出
        concatenated_features=torch.cat([features01,features02,features03,features04],dim=1)
        out=self.classifier(concatenated_features)
        return out

"""==============20260125==============="""
class SwinLNN(nn.Module):
    def __init__(self, config: Config):
        super(SwinLNN, self).__init__()
        self.config = config

        # 加载 Swin Transformer 模型，并设置为输出中间特征
        self.model = timm.create_model(
            'swin_base_patch4_window7_224',
            pretrained=config.use_online_weight,
            features_only=True,       # 返回中间特征
            out_indices=(0, 1, 2, 3)  # 提取四个阶段的特征
        )

        # 使用BiFPN替代FPN，输入通道与Swin Transformer的输出保持一致
        self.bifpn = BiFPN(
            in_channels_list=[128, 256, 512, 1024],
            out_channels=128,  # 输出统一通道数
            num_repeats=2      # BiFPN重复次数
        )

        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # # 分类头，使用融合后的特征进行分类
        # self.classifier = nn.Linear(128 * len(self.bifpn.bifpn_layers[-1]['bu_convs']) + 128, 
        #                            (config.num_classes - 1 if config.is_accumulative else config.num_classes))

        # # 初始化分类头
        # nn.init.xavier_uniform_(self.classifier.weight)
        # if self.classifier.bias is not None:
        #     nn.init.constant_(self.classifier.bias, 0)

        self.num_thresholds = 4
        self.embed_dim = 256 # 可以自行调整 16/32/64
        self.threshold_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(512, self.embed_dim),
                nn.ReLU()
            )
            for _ in range(self.num_thresholds)
        ])
        self.LNN = LNN_layer(
            feature_channels=[self.embed_dim]*4,
            hidden_size=128,
            embedding_size=1,   # 最终 logit
            ncp_type="CfC",
        )
        for seq in self.threshold_heads:
            # 找到 Sequential 中的 Linear 层（这里是第一个元素）
            linear_layer = seq[0]  # 因为Sequential里第一个是nn.Linear，第二个是ReLU
            if isinstance(linear_layer, nn.Linear):
                # 初始化权重
                nn.init.xavier_uniform_(linear_layer.weight)
                # 初始化偏置（如果存在）
                if linear_layer.bias is not None:
                    nn.init.constant_(linear_layer.bias, 0)

        # 加载自定义权重（如果提供）
        if config.weights_path:
            self.load_weights(config.weights_path)

    def load_weights(self, weights_path: str):
        weights_file = Path(weights_path)
        if not weights_file.is_file():
            raise FileNotFoundError(f"权重文件未找到: {weights_path}")

        try:
            state_dict = torch.load(weights_path, map_location='cpu')
        except Exception as e:
            raise RuntimeError(f"加载权重文件时出错: {e}")

        # 定义一个函数来仅转换 layers.{数字}. 的键名
        def rename_layers_keys(state_dict):
            new_state_dict = {}
            pattern = re.compile(r'layers\.(\d+)\.')
            for k, v in state_dict.items():
                new_k = pattern.sub(r'layers_\1.', k)
                new_state_dict[new_k] = v
            return new_state_dict

        # 转换键名
        state_dict = rename_layers_keys(state_dict)

        # 获取当前模型的骨干网络状态字典
        model_state_dict = self.model.state_dict()

        # 过滤出模型骨干的权重
        backbone_state_dict = {k: v for k, v in state_dict.items() if k in model_state_dict}

        # 加载骨干网络的权重
        missing_keys, unexpected_keys = self.model.load_state_dict(backbone_state_dict, strict=False)

        if missing_keys:
            logger.warning(f"缺少键: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"意外的键: {unexpected_keys}")

        logger.info(f"已加载 Swin Transformer 骨干网络权重来自 {weights_path}，BiFPN 和分类层保持随机初始化。")

    def forward(self, x):
        """1. shared backbone"""
        # 获取多个阶段的特征
        features = self.model(x)  # features 是一个列表，包含不同阶段的特征图

        # 确保特征图的通道维在第二维
        features = [feature.permute(0, 3, 1, 2) for feature in features]

        # 通过 BiFPN 融合特征
        bifpn_features = self.bifpn(features)

        pooled_features = []

        for f in bifpn_features:
            pooled = self.global_avg_pool(f)
            pooled = pooled.view(pooled.size(0), -1)
            pooled_features.append(pooled)

        # 连接所有特征
        concatenated_features = torch.cat(pooled_features, dim=1)

        """2. threshold embeddings"""
        threshold_embeddings = []
        for head in self.threshold_heads:
            e = head(concatenated_features)        # [B, embed_dim]
            threshold_embeddings.append(e)
        """3. LNN over severity axis"""
        # timestep order: KL ≥ 1 → KL ≥ 4
        lnn_out = self.LNN(threshold_embeddings)

        outputs = torch.cat(torch.unbind(lnn_out, dim=1), dim=1)
        # 强制单调性
        logits = torch.cumsum(outputs, dim=1)
        return logits

class Swin0126(nn.Module):
    def __init__(self, config: Config):
        super(Swin0126, self).__init__()
        self.config = config

        # 加载 Swin Transformer 模型，并设置为输出中间特征
        self.model = timm.create_model(
            'swin_base_patch4_window7_224',
            pretrained=config.use_online_weight,
            features_only=True,       # 返回中间特征
            out_indices=(0, 1, 2, 3)  # 提取四个阶段的特征
        )

        # 使用BiFPN替代FPN，输入通道与Swin Transformer的输出保持一致
        self.bifpn = BiFPN(
            in_channels_list=[128, 256, 512, 1024],
            out_channels=128,  # 输出统一通道数
            num_repeats=2      # BiFPN重复次数
        )

        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        # multi-scale LNN
        #feature_dims, hidden_dim=32, out_dim=1
        self.hidden_size=config.hidden_size
        self.embedding_size=config.embedding_size
        self.scale_lnn = LNN_layer(
            feature_channels=[128,128,128,128], #此前不小心设置为[128,128,128,128]*4
            hidden_size=self.hidden_size,
            embedding_size=self.embedding_size,   # 最终 logit
            ncp_type="CfC",
        )

        # 分类头，使用融合后的特征进行分类
        self.classifier = nn.Linear(128*4, 
                                   (config.num_classes - 1 if config.is_accumulative else config.num_classes))

        # 初始化分类头
        nn.init.xavier_uniform_(self.classifier.weight)
        if self.classifier.bias is not None:
            nn.init.constant_(self.classifier.bias, 0)

        # 加载自定义权重（如果提供）
        if config.weights_path:
            self.load_weights(config.weights_path)

    def load_weights(self, weights_path: str):
        weights_file = Path(weights_path)
        if not weights_file.is_file():
            raise FileNotFoundError(f"权重文件未找到: {weights_path}")

        try:
            state_dict = torch.load(weights_path, map_location='cpu')
        except Exception as e:
            raise RuntimeError(f"加载权重文件时出错: {e}")

        # 定义一个函数来仅转换 layers.{数字}. 的键名
        def rename_layers_keys(state_dict):
            new_state_dict = {}
            pattern = re.compile(r'layers\.(\d+)\.')
            for k, v in state_dict.items():
                new_k = pattern.sub(r'layers_\1.', k)
                new_state_dict[new_k] = v
            return new_state_dict

        # 转换键名
        state_dict = rename_layers_keys(state_dict)

        # 获取当前模型的骨干网络状态字典
        model_state_dict = self.model.state_dict()

        # 过滤出模型骨干的权重
        backbone_state_dict = {k: v for k, v in state_dict.items() if k in model_state_dict}

        # 加载骨干网络的权重
        missing_keys, unexpected_keys = self.model.load_state_dict(backbone_state_dict, strict=False)

        if missing_keys:
            logger.warning(f"缺少键: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"意外的键: {unexpected_keys}")

        logger.info(f"已加载 Swin Transformer 骨干网络权重来自 {weights_path}，BiFPN 和分类层保持随机初始化。")

    def forward(self, x):
        """1. shared backbone"""
        # 获取多个阶段的特征
        features = self.model(x)  # features 是一个列表，包含不同阶段的特征图

        # 确保特征图的通道维在第二维
        features = [feature.permute(0, 3, 1, 2) for feature in features]

        # 通过 BiFPN 融合特征
        bifpn_features = self.bifpn(features)

        pooled_features = []

        for f in bifpn_features:
            pooled = self.global_avg_pool(f)
            pooled = pooled.view(pooled.size(0), -1)
            pooled_features.append(pooled)

        # 4. LNN over scale axis
        z = self.scale_lnn(pooled_features)  # (B, 128)
        z_flatten = z.flatten(1)  # 从第1维开始展平（保留batch维），结果 [B, 4*128=512]

        # concatenated_lnn_features = torch.cat(z, dim=1)
        out=self.classifier(z_flatten)
        return out

# 单SwinTransformerBiFPN backbone 512维feature copy4次 作为4个时间步传入LNN
class Swin0127(nn.Module):
    def __init__(self, config: Config):
        super(Swin0127, self).__init__()
        self.config = config

        # 加载 Swin Transformer 模型，并设置为输出中间特征
        self.model = timm.create_model(
            'swin_base_patch4_window7_224',
            pretrained=config.use_online_weight,
            features_only=True,       # 返回中间特征
            out_indices=(0, 1, 2, 3)  # 提取四个阶段的特征
        )

        # 使用BiFPN替代FPN，输入通道与Swin Transformer的输出保持一致
        self.bifpn = BiFPN(
            in_channels_list=[128, 256, 512, 1024],
            out_channels=128,  # 输出统一通道数
            num_repeats=2      # BiFPN重复次数
        )

        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        # multi-scale LNN
        #feature_dims, hidden_dim=32, out_dim=1
        self.hidden_size=config.hidden_size
        self.embedding_size=config.embedding_size
        self.scale_lnn = LNN_layer(
            feature_channels=[512,512,512,512],
            hidden_size=self.hidden_size,
            embedding_size=self.embedding_size,   # 最终 logit
            ncp_type="CfC",
        )

        # 加载自定义权重（如果提供）
        if config.weights_path:
            self.load_weights(config.weights_path)

    def load_weights(self, weights_path: str):
        weights_file = Path(weights_path)
        if not weights_file.is_file():
            raise FileNotFoundError(f"权重文件未找到: {weights_path}")

        try:
            state_dict = torch.load(weights_path, map_location='cpu')
        except Exception as e:
            raise RuntimeError(f"加载权重文件时出错: {e}")

        # 定义一个函数来仅转换 layers.{数字}. 的键名
        def rename_layers_keys(state_dict):
            new_state_dict = {}
            pattern = re.compile(r'layers\.(\d+)\.')
            for k, v in state_dict.items():
                new_k = pattern.sub(r'layers_\1.', k)
                new_state_dict[new_k] = v
            return new_state_dict

        # 转换键名
        state_dict = rename_layers_keys(state_dict)

        # 获取当前模型的骨干网络状态字典
        model_state_dict = self.model.state_dict()

        # 过滤出模型骨干的权重
        backbone_state_dict = {k: v for k, v in state_dict.items() if k in model_state_dict}

        # 加载骨干网络的权重
        missing_keys, unexpected_keys = self.model.load_state_dict(backbone_state_dict, strict=False)

        if missing_keys:
            logger.warning(f"缺少键: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"意外的键: {unexpected_keys}")

        logger.info(f"已加载 Swin Transformer 骨干网络权重来自 {weights_path}，BiFPN 和分类层保持随机初始化。")

    def forward(self, x):
        """1. shared backbone"""
        # 获取多个阶段的特征
        features = self.model(x)  # features 是一个列表，包含不同阶段的特征图

        # 确保特征图的通道维在第二维
        features = [feature.permute(0, 3, 1, 2) for feature in features]

        # 通过 BiFPN 融合特征
        bifpn_features = self.bifpn(features)

        pooled_features = []

        for f in bifpn_features:
            pooled = self.global_avg_pool(f)
            pooled = pooled.view(pooled.size(0), -1)
            pooled_features.append(pooled)

        concatenated_features=torch.cat(pooled_features,dim=1)
        lnn_features=concatenated_features.unsqueeze(1).repeat(1, 4, 1)
        lnn_features_list = [lnn_features[:, t, :] for t in range(4)]
    
        # 传入LNN_layer的是拆分后的列表
        lnn_out = self.scale_lnn(lnn_features_list) 
        out=torch.cat(torch.unbind(lnn_out, dim=1), dim=1)
        return out
    
"""============LNN作门控机制使用============="""
class ScaleLNNGate(nn.Module):
    """
    LNN-based severity trend propagation across scales
    """
    def __init__(self, feature_dim, hidden_dim=32):
        super().__init__()

        # CfC 只负责产生 severity latent state
        self.lnn = CfC(
            input_size=feature_dim,
            units=hidden_dim
        )

        # 用一个轻量 head 生成 gate
        self.gate_head = nn.Linear(hidden_dim, 1)
        nn.init.xavier_uniform_(self.gate_head.weight)
        if self.gate_head.bias is not None:
            nn.init.constant_(self.gate_head.bias, 0)

    def forward(self, tokens):
        """
        tokens: [B, 4, C]  (P2 → P5)
        returns:
            gates: [B, 4, 1]
        """
        B, T, C = tokens.shape
        h = None
        gates = []

        for t in range(T):
            h, h = self.lnn(tokens[:, t, :], h)
            g = self.gate_head(h)   # [B,1]
            gates.append(g)

        gates = torch.stack(gates, dim=1)
        return torch.sigmoid(gates)
class ScaleLNNGate1(nn.Module):
    def __init__(
        self,
        feature_channels,
        hidden_size,
        embedding_size,
        ncp_type="CfC",
        # exp_dir=None,
    ):
        super().__init__()
        self.feature_channels = feature_channels
        self.hidden_size = hidden_size
        self.embedding_size = embedding_size
        self.sequence_length = len(feature_channels)

        # self.feature_proj = nn.ModuleList([
        #     nn.Conv2d(ch, hidden_size, kernel_size=1) for ch in feature_channels
        # ]) #20260112:虽然不用调整通道维大小 但该卷积层可先暂时保存

        # 只有批次维和通道维，没有空间维度 所以改1x1卷积为mlp
        self.feature_proj=nn.ModuleList([
            nn.Linear(ch,hidden_size) for ch in feature_channels
        ])
        self._init_feature_proj()

        self.wiring = AutoNCP(hidden_size, embedding_size)

        if ncp_type == "CfC":
            self.rnn = CfC(hidden_size, self.wiring, batch_first=True)
        elif ncp_type == "LTC":
            self.rnn = LTC(hidden_size, self.wiring, batch_first=True)
        else:
            raise ValueError("Unsupported ncp_type. Choose 'CfC' or 'LTC'")

        # if exp_dir is not None:
        #     self.make_wiring_diagram(path=exp_dir, layout="kamada")
    def _init_feature_proj(self):
        """专门初始化feature_proj中的MLP层（Linear）"""
        for linear_layer in self.feature_proj:
            # 1. 权重初始化：He均匀初始化（适配ReLU激活）
            # 参数说明：
            # - a=0: ReLU的负斜率为0（普通ReLU），如果用LeakyReLU需设置对应斜率
            # - mode='fan_out': 推荐的模式，适配卷积/线性层的维度逻辑
            # - nonlinearity='relu': 指定激活函数为ReLU
            nn.init.xavier_uniform_(
                linear_layer.weight,
            )
            # 2. 偏置初始化：默认初始化为0（稳定且通用）
            if linear_layer.bias is not None:
                nn.init.constant_(linear_layer.bias, 0.0)
    
    def forward(self, features):
        """
        Cry20260112
        features: List[Tensor], each (B, C_i), expected order: [model04,model03,model02,model01]
        returns: embeddings (B, embedding_size, H0, W0) aligned to features[0]
        问题:经过液体层后是要直接输出分类概率 还是输出特征 再接一个分类器

        """
        """
        features: List[Tensor], each (B, C_i, H_i, W_i), expected order: [hd5, h4, h3, h2, h1]
        returns: embeddings (B, embedding_size, H0, W0) aligned to features[0]
        """
        # 关键添加：校验输入类型和长度，避免迭代错误（强制输入为列表，否则报错提醒）
        assert isinstance(features, (list, tuple)), f"features必须是list/tuple，当前是{type(features)}"
        assert len(features) == self.sequence_length, f"features长度必须为{self.sequence_length}，当前是{len(features)}"

        # assert isinstance(features, (list, tuple)) and len(features) > 0
        # B0, _, H0, W0 = features[0].shape
        tokens = [F.relu(p(f)) for p, f in zip(self.feature_proj, features)]
        # 2. stack as time sequence
        x = torch.stack(tokens, dim=1)   # [B, T, hidden_dim]
        out,_=self.rnn(x)
        out=torch.sigmoid(out).squeeze(-1)
        return out


class ConfigurableSpatialAttention(nn.Module):
    """可配置的空间注意力模块"""
    def __init__(self, kernel_size: int = 7, enabled: bool = True):
        super().__init__()
        self.enabled = enabled
        if self.enabled:
            assert kernel_size in (3, 7, 15), "kernel_size must be 3, 7, or 15"
            padding = kernel_size // 2
            self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
            self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
            
        # x: [B, C, H, W]
        avg_out = torch.mean(x, dim=1, keepdim=True)         # [B, 1, H, W]
        max_out, _ = torch.max(x, dim=1, keepdim=True)       # [B, 1, H, W]
        y = torch.cat([avg_out, max_out], dim=1)             # [B, 2, H, W]
        y = self.conv(y)                                     # [B, 1, H, W]
        attention = self.sigmoid(y)                          # [B, 1, H, W]
        return x * attention                                 # 广播相乘

class ConfigurableBiFPN(nn.Module):
    """支持消融实验的BiFPN"""
    def __init__(self, in_channels_list, out_channels, num_repeats=3, 
                 use_attention=True, attention_kernel_size=7):
        super(ConfigurableBiFPN, self).__init__()
        self.num_levels = len(in_channels_list)
        self.out_channels = out_channels
        self.num_repeats = max(0, num_repeats)  # 确保非负
        
        if self.num_repeats == 0:
            # 如果不使用BiFPN，只做简单的特征投影
            self.input_convs = nn.ModuleList()
            for in_channels in in_channels_list:
                self.input_convs.append(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1)
                )
            return
        
        # 输入投影层
        self.input_convs = nn.ModuleList()
        for in_channels in in_channels_list:
            self.input_convs.append(
                nn.Conv2d(in_channels, out_channels, kernel_size=1)
            )
        
        # 创建BiFPN层
        self.bifpn_layers = nn.ModuleList()
        for _ in range(self.num_repeats):
            bifpn_layer = nn.ModuleDict({
                # 从上到下路径
                'td_convs': nn.ModuleList([
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
                    for _ in range(self.num_levels - 1)
                ]),
                'td_weights': nn.ModuleList([
                    WeightedFeatureFusion(2)
                    for _ in range(self.num_levels - 1)
                ]),
                
                # 从下到上路径
                'bu_convs': nn.ModuleList([
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
                    for _ in range(self.num_levels - 1)
                ]),
                'bu_weights': nn.ModuleList([
                    WeightedFeatureFusion(2 if i == self.num_levels - 1 else 3)
                    # WeightedFeatureFusion(2 if i == 0 else 3)
                    for i in range(self.num_levels - 1)
                ]),
                
                # 空间注意力模块
                'td_attns': nn.ModuleList([
                    ConfigurableSpatialAttention(attention_kernel_size, use_attention)
                    for _ in range(self.num_levels - 1)
                ]),
                'bu_attns': nn.ModuleList([
                    ConfigurableSpatialAttention(attention_kernel_size, use_attention)
                    for _ in range(self.num_levels - 1)
                ])
            })
            self.bifpn_layers.append(bifpn_layer)
    
    def forward(self, inputs):
        # 投影所有输入特征
        features = [conv(feature) for conv, feature in zip(self.input_convs, inputs)]
        
        if self.num_repeats == 0:
            # 不使用BiFPN，直接返回投影后的特征
            return features
        
        # 处理每个BiFPN层
        for bifpn_layer in self.bifpn_layers:
            original_features = features.copy()
            
            # 自顶向下路径
            td_features = [features[-1]]
            for level in range(self.num_levels - 2, -1, -1):
                higher_feature = F.interpolate(
                    td_features[0], scale_factor=2, mode='nearest'
                )
                
                inputs_to_fuse = [
                    bifpn_layer['td_attns'][self.num_levels - level - 2](higher_feature),
                    original_features[level]
                ]
                fused_feature = bifpn_layer['td_weights'][self.num_levels - level - 2](inputs_to_fuse)
                fused_feature = bifpn_layer['td_convs'][self.num_levels - level - 2](fused_feature)
                td_features.insert(0, fused_feature)
            
            # 自底向上路径
            bu_features = [td_features[0]]
            for level in range(1, self.num_levels):
                lower_feature = F.interpolate(
                    bu_features[-1], scale_factor=0.5, mode='nearest'
                )
                # lower_feature = F.adaptive_avg_pool2d(bu_features[-1], output_size=(td_features[level].shape[2], td_features[level].shape[3]))
                if level == self.num_levels - 1:
                # if level == 1:
                    inputs_to_fuse = [
                        bifpn_layer['bu_attns'][level - 1](lower_feature),
                        td_features[level]
                    ]
                else:
                    inputs_to_fuse = [
                        bifpn_layer['bu_attns'][level - 1](lower_feature),
                        td_features[level],
                        original_features[level]
                    ]
                
                fused_feature = bifpn_layer['bu_weights'][level - 1](inputs_to_fuse)
                fused_feature = bifpn_layer['bu_convs'][level - 1](fused_feature)
                bu_features.append(fused_feature)
            
            features = bu_features
        
        return features

"""============SwinBiFPN_LNNGate==============="""
class SwinBiFPN_LNNGate(nn.Module):
    """支持消融实验的SwinTransformer with BiFPN模型"""
    def __init__(self, config: Config):
        super(SwinBiFPN_LNNGate, self).__init__()
        self.config = config

        # 加载Swin Transformer模型
        self.model = timm.create_model(
            'swin_base_patch4_window7_224',
            pretrained=config.use_online_weight,
            features_only=True,
            out_indices=config.feature_indices  # 根据配置选择特征层
        )

        # 根据选择的特征层确定输入通道数
        channel_map = {0: 128, 1: 256, 2: 512, 3: 1024}
        in_channels_list = [channel_map[i] for i in config.feature_indices]

        # 根据配置创建BiFPN或跳过
        if config.bifpn_num_repeats > 0:
            self.bifpn = ConfigurableBiFPN(
                in_channels_list=in_channels_list,
                out_channels=config.bifpn_out_channels,
                num_repeats=config.bifpn_num_repeats,
                use_attention=config.use_spatial_attention,
                attention_kernel_size=config.attention_kernel_size
            )
            # 分类器输入维度
            classifier_input_dim = config.bifpn_out_channels * len(config.feature_indices)
        else:
            # 不使用BiFPN，直接使用原始特征
            self.bifpn = None
            classifier_input_dim = sum(in_channels_list)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        # self.scale_lnn = ScaleLNNGate1(feature_channels=[config.bifpn_out_channels,config.bifpn_out_channels,config.bifpn_out_channels],hidden_size=config.hidden_dim,embedding_size=1)
        self.scale_lnn = ScaleLNNGate1(feature_channels=[config.bifpn_out_channels]*len(config.feature_indices),hidden_size=config.hidden_dim,embedding_size=1)

        # 分类头
        self.classifier = nn.Linear(
            classifier_input_dim,
            (config.num_classes - 1 if config.is_accumulative else config.num_classes)
        )

        # 初始化分类头
        nn.init.xavier_uniform_(self.classifier.weight)
        if self.classifier.bias is not None:
            nn.init.constant_(self.classifier.bias, 0)

        # 加载预训练权重
        if config.weights_path:
            self.load_weights(config.weights_path)

    def load_weights(self, weights_path: str):

        weights_file = Path(weights_path)
        # "/root/autodl-tmp/knee_kl_grading-feature-fix_bifpn/ablation_study/logs/feat-123_20251218_090847/models/model_best_feat-123.pth"
        # "/root/autodl-tmp/2stage_LNN_20260116/knee_kl_0302_SwinLNN_abaltion1/ablation_study/best_LNNGate_model_reverse/best_model_exp_1_acc_71.20.pth"
        if not weights_file.is_file():
            logger.warning(f"权重文件未找到: {weights_path}")
            return

        checkpoint = torch.load(weights_path, map_location="cpu")

        # 如果是 checkpoint
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        new_state_dict = {}

        import re

        for k, v in state_dict.items():

            new_k = "model." + k

            new_k = re.sub(r'layers\.(\d+)', r'layers_\1', new_k)

            new_state_dict[new_k] = v

        missing_keys, unexpected_keys = self.load_state_dict(
            new_state_dict,
            strict=False
        )
        print(state_dict.keys())

        print("missing keys:", len(missing_keys))
        print("unexpected keys:", len(unexpected_keys))
        if missing_keys:
            logger.warning(f"缺少键: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"意外的键: {unexpected_keys}")
        

    def forward(self, x):
        feats = self.model(x)          # Swin stages
        feats = [f.permute(0,3,1,2) for f in feats]
        P2, P3, P4, P5 = self.bifpn(feats)
        # P2, P3, P4 = self.bifpn(feats)

        # 1. scale tokens
        # tokens = torch.stack(
        #     # [self.gap(P).flatten(1) for P in [P2, P3, P4, P5]],
        #     [self.gap(P).flatten(1) for P in [P2, P3, P4]],
        #     dim=1
        # )  # [B,4,C]
        # tokens = [self.gap(P).flatten(1) for P in [P2, P3, P4,P5]]
        tokens = [self.gap(P).flatten(1) for P in [P5, P4, P3, P2]]
            

        # 2. LNN gates
        gates = self.scale_lnn(tokens)    # [B,4,1]

        # 3. feature modulation
        modulated = [
            P2 * gates[:,3].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1),
            P3 * gates[:,2].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1),
            P4 * gates[:,1].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1),
            P5 * gates[:,0].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1),
        ]

        # 4. classification
        pooled = [self.gap(p).flatten(1) for p in modulated]
        fused = torch.cat(pooled, dim=1)
        logits=self.classifier(fused)

        return logits,gates
"""====================================="""

from typing import Type, Dict

# 模型注册表
MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {
    'resnet18': ResNetClassifier,
    'resnet34': ResNetClassifier,
    'resnet50': ResNetClassifier,
    'resnet101': ResNetClassifier,
    'resnet152': ResNetClassifier,
    'vit_base_patch16_224': ViTClassifier,
    'vit_large_patch16_224': ViTClassifier,
    'swin_base_patch4_window7_224': SwinClassifier,
    'swin_with_fpn': SwinClassifierWithFPN,
    'swin_with_bifpn': SwinTransformerWithBiFPN,
    'swin_large_patch4_window7_224': SwinClassifier,
    'cct_14_224': CCTClassifier,
    'mae': ViTClassifierWithMAE,
    'nfnet_f6': NFNetClassifier,
    'SwinTransformerWithBiFPN_3level':SwinTransformerWithBiFPN_3level,
    'Swin4model_LNN':Swin4model_LNN,
    'Swin4model_LNN2':Swin4model_LNN2,
    'Swin4model_LNN3':Swin4model_LNN3,
    'Swin4model_LNN4':Swin4model_LNN4,
    'Swin4model':Swin4model,
    'SwinLNN':SwinLNN,
    'Swin0126':Swin0126,
    'Swin0127':Swin0127,
    'SwinBiFPN_LNNGate':SwinBiFPN_LNNGate,

    # 添加其他模型映射
}

def create_model(config: Config) -> nn.Module:
    """
    根据配置创建并返回对应的模型实例。

    Args:
        config (Config): 模型配置。

    Returns:
        nn.Module: 具体的模型实例。
    """
    if config.model_variant not in MODEL_REGISTRY:
        supported = ', '.join(MODEL_REGISTRY.keys())
        raise ValueError(f"模型变体 '{config.model_variant}' 不存在于注册表中。支持的模型有: {supported}")
    model_class = MODEL_REGISTRY[config.model_variant]
    return model_class(config)

if __name__ == '__main__':
    # 测试不同的分类器模型
    config = Config()

    # 列出所有 ViT、Swin、CCT 和 ResNet 模型
    available_vits = timm.list_models('*vit*', pretrained=False)
    available_swins = timm.list_models('*swin*', pretrained=False)
    available_ccts = timm.list_models('*cct*', pretrained=False)
    available_resnets = timm.list_models('*resnet*', pretrained=False)

    print("可用的ViT模型:", available_vits)
    print("可用的Swin模型:", available_swins)
    print("可用的CCT模型:", available_ccts)
    print("可用的ResNet模型:", available_resnets)

    # 创建模型实例
    model = create_model(config)
    print(model)

    # 创建一个假的输入张量
    x = torch.randn(2, 3, 224, 224)
    output = model(x)
    print(output.shape)  # 预期输出: [2, 5]
