# LoRA（Low-Rank Adaptation）模块
# LoRA是一种参数高效的微调方法，通过低秩分解来减少可训练参数数量

import torch
from torch import optim, nn


class LoRA(nn.Module):
    """
    LoRA（Low-Rank Adaptation）模块

    核心思想：
    - 原始权重矩阵W保持冻结
    - 添加低秩分解的可训练矩阵：ΔW = B·A
    - 前向传播：y = W·x + α·B·A·x
    - 这样只需要训练A和B两个小矩阵，大大减少参数量

    优点：
    - 参数量减少：从O(d_in × d_out)降低到O((d_in + d_out) × rank)
    - 训练速度快
    - 易于切换不同的微调任务
    """
    def __init__(self, in_features, out_features, rank):
        """
        Args:
            in_features: 输入特征维度
            out_features: 输出特征维度
            rank: LoRA的秩（rank），控制低秩矩阵的大小，通常为8或16
        """
        super().__init__()
        self.rank = rank  # LoRA的秩
        # 低秩矩阵A：将输入从in_features投影到rank维
        self.A = nn.Linear(in_features, rank, bias=False)
        # 低秩矩阵B：将rank维投影回out_features
        self.B = nn.Linear(rank, out_features, bias=False)

        # 初始化策略：
        # A使用高斯初始化（均值0，标准差0.02）
        self.A.weight.data.normal_(mean=0.0, std=0.02)
        # B初始化为0，这样在训练开始时LoRA的贡献为0
        self.B.weight.data.zero_()

    def forward(self, x):
        """
        前向传播：计算LoRA的贡献 B(A(x))

        Args:
            x: 输入张量

        Returns:
            LoRA的输出，将与原始权重的输出相加
        """
        return self.B(self.A(x))


def apply_lora(model, rank=8):
    """
    为模型中的所有方阵线性层应用LoRA

    工作流程：
    1. 遍历模型中的所有模块
    2. 找到所有方阵线性层（输入维度 == 输出维度）
    3. 为每个线性层添加LoRA模块
    4. 修改前向传播：y = W·x + LoRA(x)

    Args:
        model: 要应用LoRA的模型
        rank: LoRA的秩，默认为8
    """
    for name, module in model.named_modules():
        # 只对方阵线性层应用LoRA（输入维度 == 输出维度）
        if isinstance(module, nn.Linear) and module.weight.shape[0] == module.weight.shape[1]:
            # 创建LoRA模块
            lora = LoRA(module.weight.shape[0], module.weight.shape[1], rank=rank).to(model.device)
            # 将LoRA模块附加到线性层
            setattr(module, "lora", lora)
            original_forward = module.forward

            # 定义新的前向传播函数：原始输出 + LoRA输出
            def forward_with_lora(x, layer1=original_forward, layer2=lora):
                return layer1(x) + layer2(x)

            # 替换模块的前向传播方法
            module.forward = forward_with_lora


def load_lora(model, path):
    """
    从文件加载LoRA权重

    Args:
        model: 已应用LoRA的模型
        path: LoRA权重文件路径
    """
    # 加载保存的LoRA权重
    state_dict = torch.load(path, map_location=model.device)

    # 为每个模块加载对应的LoRA权重
    for name, module in model.named_modules():
        if hasattr(module, 'lora'):
            # 提取该模块的LoRA权重
            lora_state = {k.replace(f'{name}.lora.', ''): v for k, v in state_dict.items() if f'{name}.lora.' in k}
            # 加载到LoRA模块
            module.lora.load_state_dict(lora_state)


def save_lora(model, path):
    """
    保存模型中所有LoRA模块的权重

    Args:
        model: 已应用LoRA的模型
        path: 保存LoRA权重的文件路径
    """
    state_dict = {}

    # 遍历所有模块，收集LoRA权重
    for name, module in model.named_modules():
        if hasattr(module, 'lora'):
            # 为每个LoRA权重添加模块名前缀
            lora_state = {f'{name}.lora.{k}': v for k, v in module.lora.state_dict().items()}
            state_dict.update(lora_state)

    # 保存到文件
    torch.save(state_dict, path)
