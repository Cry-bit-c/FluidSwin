import torch
import torch.nn as nn
import torch.nn.functional as F

def convert_class_weights(class_weights, num_classes):
    pos_weights = []
    neg_weights = []
    for k in range(num_classes - 1):
        pos = class_weights[k+1:]
        neg = class_weights[:k+1]
        pos_weights.append(float(torch.tensor(pos).mean()))
        neg_weights.append(float(torch.tensor(neg).mean()))
    return pos_weights, neg_weights

# 累积交叉熵损失函数
class CumulativeCrossEntropyLoss(nn.Module):
    def __init__(self, num_classes, weight=None, label_smoothing=0.0):
        """
        初始化累积交叉熵损失函数

        参数:
            num_classes: 有序类别的数量
            weight (Tensor, optional): 每个类别的权重。默认为 None。
            label_smoothing (float, optional): 标签平滑系数。默认为 0.0。
                这里的平滑只在类别切换处进行局部平滑。
        """
        super(CumulativeCrossEntropyLoss, self).__init__()
        if num_classes < 2:
            raise ValueError("有序类别的数量必须大于等于2。")
        self.num_classes = num_classes
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, outputs, targets):
        """
        计算累积交叉熵损失

        参数:
            outputs: 模型预测的 logits 输出，形状为 (batch_size, num_classes - 1)
            targets: 真实类别标签，形状为 (batch_size,)
        
        返回:
            累积交叉熵损失值
        """
        if outputs.shape[1] != self.num_classes - 1:
            raise ValueError(f"预期输出有 {self.num_classes - 1} 个类别，但得到了 {outputs.shape[1]} 个。")

        # 构造累积标签
        # 例如：真实标签 0 -> [0,0,...,0]；真实标签 1 -> [1,0,...,0]；真实标签 2 -> [1,1,0,...,0]等
        cumulative_targets = torch.zeros((targets.size(0), self.num_classes - 1), device=targets.device)
        for i in range(1, self.num_classes):
            cumulative_targets[:, i - 1] = (targets >= i).float()

        # 如果设置了标签平滑，我们采用局部平滑方法：
        if self.label_smoothing > 0:
            # 对于每个样本，仅在最后一个1及其紧跟位置进行平滑
            # 例如，对 [1, 0, 0, 0] 进行平滑，平滑后变为 [(1 - epsilon), epsilon, 0, 0]
            # 对 [1, 1, 0, 0] 平滑后变为 [1, (1 - epsilon), epsilon, 0]
            smoothed_targets = cumulative_targets.clone()

            batch_size, num_outputs = cumulative_targets.shape
            eps = self.label_smoothing  # 平滑系数
            for i in range(batch_size):
                row = cumulative_targets[i]  # 该样本的累积标签，形如 [1, 1, 0, 0] 或 [1, 0, 0, 0]等
                # 找到所有1的索引
                ones_idx = (row == 1).nonzero(as_tuple=False)
                if ones_idx.numel() > 0:
                    # 取最后一个1的索引
                    last_one = ones_idx[-1].item()
                    # 如果最后一个1不是最后一维，则对该位置和下一位置进行局部平滑
                    if last_one < num_outputs:
                        # 对最后一个1平滑，即从1变为 1-eps
                        smoothed_targets[i, last_one] = 1 - eps
                        # 对紧跟的位置（原本为0）平滑为 eps
                        if last_one + 1 < num_outputs:
                            smoothed_targets[i, last_one + 1] = eps
                        # 其他位置保持不变
                else:
                    # 如果没有1，即全为0，则对第一个位置进行平滑
                    smoothed_targets[i, 0] = eps

            cumulative_targets = smoothed_targets

        # 构造权重矩阵
        if self.weight is not None:
            weight = self.weight.to(targets.device) if isinstance(self.weight, torch.Tensor) else self.weight
            class_w = weight.cpu().tolist() if isinstance(weight, torch.Tensor) else weight

            pos_w, neg_w = convert_class_weights(class_w, self.num_classes)
            weight_matrix = torch.zeros_like(cumulative_targets)
            for k in range(self.num_classes - 1):
                weight_matrix[:, k] = cumulative_targets[:, k] * pos_w[k] + (1 - cumulative_targets[:, k]) * neg_w[k]
        else:
            weight_matrix = None

        # 计算 Sigmoid 后的预测概率
        probs = torch.sigmoid(outputs)
        # 计算二元交叉熵损失，注意此处我们使用'reduction=mean'来求均值
        loss = F.binary_cross_entropy(probs, cumulative_targets, weight=weight_matrix, reduction='mean')
        return loss
    
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=1.0, reduction='mean', label_smoothing=0.0):
        """
        初始化 Focal Loss

        参数:
            alpha (list or None): 每个类别的权重列表。如果为 None，则所有类别权重相同。
            gamma (float): 聚焦参数，默认值为 1.0。
            reduction (str): 损失的归约方式，'none' | 'mean' | 'sum'，默认值为 'mean'。
            label_smoothing (float): 标签平滑参数，默认值为 0.0。
        """
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing

        if isinstance(alpha, (list, tuple)):
            self.alpha = torch.tensor(alpha, dtype=torch.float32)
        elif isinstance(alpha, torch.Tensor):
            self.alpha = alpha
        elif alpha is None:
            self.alpha = None
        else:
            raise TypeError("alpha 参数必须是 list, tuple, torch.Tensor 或 None")

    def forward(self, inputs, targets):
        """
        前向传播

        参数:
            inputs (Tensor): 模型的输出 logits，形状为 (N, C)。
            targets (Tensor): 真实标签，形状为 (N,)。

        返回:
            Tensor: 计算得到的 Focal Loss。
        """
        if self.label_smoothing > 0:
            num_classes = inputs.size(1)
            with torch.no_grad():
                # 创建平滑后的标签
                true_dist = torch.zeros_like(inputs)
                true_dist.fill_(self.label_smoothing / (num_classes - 1))
                true_dist.scatter_(1, targets.data.unsqueeze(1), 1.0 - self.label_smoothing)
        else:
            true_dist = F.one_hot(targets, num_classes=inputs.size(1)).float()

        ce_loss = -true_dist * F.log_softmax(inputs, dim=1)
        pt = torch.exp(-ce_loss.sum(dim=1))
        focal_loss = ((1 - pt) ** self.gamma * ce_loss.sum(dim=1))

        if self.alpha is not None:
            alpha = self.alpha.to(inputs.device)
            at = alpha.gather(0, targets)
            focal_loss = focal_loss * at

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class CrossEntropyLoss(nn.Module):
    def __init__(self, weight=None, reduction='mean', label_smoothing=0.0):
        """
        初始化交叉熵损失函数

        参数:
            weight (Tensor, optional): 每个类别的权重。默认为 None。
            reduction (str): 损失的归约方式，'none' | 'mean' | 'sum'，默认值为 'mean'。
            label_smoothing (float): 标签平滑参数，默认值为 0.0。
        """
        super(CrossEntropyLoss, self).__init__()
        self.reduction = reduction
        self.label_smoothing = label_smoothing

        if isinstance(weight, (list, tuple)):
            self.weight = torch.tensor(weight, dtype=torch.float32)
        elif isinstance(weight, torch.Tensor):
            self.weight = weight
        elif weight is None:
            self.weight = None
        else:
            raise TypeError("weight 参数必须是 list, tuple, torch.Tensor 或 None")

    def forward(self, inputs, targets):
        """
        前向传播

        参数:
            inputs (Tensor): 模型的输出 logits，形状为 (N, C)。
            targets (Tensor): 真实标签，形状为 (N,)。

        返回:
            Tensor: 计算得到的交叉熵损失。
        """
        weight = self.weight.to(inputs.device) if self.weight is not None else None
        return F.cross_entropy(inputs, targets, weight=weight, reduction=self.reduction, label_smoothing=self.label_smoothing)

"""=========29260228=========="""
class GateRegularizationLoss(nn.Module):
    """
    门控平滑正则项:
        L_gate = mean( g * (1 - g) )
    用于避免 LNN gate 输出过度饱和到 0 或 1。
    """
    def __init__(self):
        super(GateRegularizationLoss, self).__init__()

    def forward(self, gates):
        """
        参数:
            gates: Tensor, shape [B, S, 1]
                   由 LNN 输出的动态权重 (0~1)
        返回:
            标量 float 的正则损失
        """
        # gates: [B, S, 1] → [B, S]
        g = gates.squeeze(-1)

        # L_gate = mean( g * (1 - g) )
        reg = (g * (1 - g)).mean()

        return reg
class SemanticAwareGateLoss(nn.Module):
    """
    Semantic-aware Contrastive Gate Loss
    ------------------------------------
    L_gate = sum_{i<j}  D_ij * exp( - (g_i - g_j)^2 )

    特性：
    - 惩罚语义“远”的尺度权重相似（不合理）
    - 允许语义“近”的尺度权重相似（合理）
    - 完全符合 KL 序数分级的层级结构
    """
    def __init__(self):
        super(SemanticAwareGateLoss, self).__init__()

    def forward(self, gates):
        """
        参数:
            gates: Tensor, [B, S, 1]
                   LNN 生成的动态 gate 权重 (0~1)
        返回:
            标量损失值
        """
        # gates: [B, S, 1] → [B, S]
        g = gates.squeeze(-1)   # shape [B, S]
        B, S = g.size()

        # 语义距离矩阵 D_ij = |i-j|
        device = g.device
        idx = torch.arange(S, device=device)
        D = torch.abs(idx.unsqueeze(0) - idx.unsqueeze(1))  # [S, S]

        # 只取上三角 i<j
        loss = 0.0
        count = 0

        for i in range(S):
            for j in range(i+1, S):
                dij = D[i, j]

                # similarity S_ij = exp(-(g_i - g_j)^2)
                sim = torch.exp(-(g[:, i] - g[:, j]) ** 2)  # [B]

                # loss = sum(D_ij * sim)
                loss += (dij * sim).mean()
                count += 1

        return loss / count
