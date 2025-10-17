# MiniMind 快速参考指南

## 🚀 快速开始

### 1. 模型架构理解

**核心概念**：
- **RMSNorm**: 比LayerNorm更高效的归一化方法
- **RoPE**: 旋转位置编码，支持长序列外推
- **GQA**: 分组查询注意力，减少KV缓存
- **SwiGLU**: 前馈网络激活函数
- **MoE**: 混合专家，条件计算提高效率

**关键文件**: `../model/model_minimind.py`

### 2. 数据处理

**四种数据集**：
1. **PretrainDataset**: 预训练数据（纯文本）
2. **SFTDataset**: 监督微调数据（对话格式）
3. **DPODataset**: 偏好优化数据（chosen/rejected对）
4. **RLAIFDataset**: 强化学习数据（提示+回答）

**关键文件**: `../dataset/lm_dataset.py`

### 3. 训练流程

```
预训练 → 监督微调 → LoRA微调 → DPO/RLHF
```

**关键文件**:
- `../trainer/train_pretrain.py` - 预训练
- `../trainer/train_full_sft.py` - 全参数微调
- `../trainer/train_lora.py` - LoRA微调

### 4. 推理部署

**三种方式**：
1. **本地推理**: `../eval_model.py`
2. **API服务**: `../scripts/serve_openai_api.py`
3. **Web界面**: `../scripts/web_demo.py`

## 📚 关键概念解释

### LoRA（Low-Rank Adaptation）

```
原始权重: W (d_in × d_out)
LoRA贡献: ΔW = B·A (rank << min(d_in, d_out))
前向传播: y = W·x + α·B·A·x
```

**优势**:
- 参数量: O((d_in + d_out) × rank) vs O(d_in × d_out)
- 训练速度快
- 易于切换任务

### MoE（Mixture of Experts）

```
门控网络选择top-k专家
每个token可以由不同的专家处理
支持条件计算，提高效率
```

**关键参数**:
- `num_experts_per_tok`: 每个token选择的专家数
- `n_routed_experts`: 总专家数
- `n_shared_experts`: 共享专家数

### 损失掩码（Loss Mask）

```
预训练: 所有非padding位置计算损失
SFT: 只在助手回复部分计算损失
DPO: 只在生成部分计算损失
```

## 🔧 常用命令

### 预训练
```bash
cd ../trainer
python train_pretrain.py --epochs 1 --batch_size 32
```

### 监督微调
```bash
cd ../trainer
python train_full_sft.py --epochs 3 --batch_size 16
```

### LoRA微调
```bash
cd ../trainer
python train_lora.py --epochs 5 --batch_size 32
```

### 模型评估
```bash
cd ..
python eval_model.py --load 1 --model_mode 1
```

### 启动API服务
```bash
cd ../scripts
python serve_openai_api.py --port 8000
```

### 启动Web界面
```bash
cd ../scripts
streamlit run web_demo.py
```

### 模型格式转换
```bash
cd ../scripts
python convert_model.py
```

## 📊 模型配置参考

### MiniMind2 (104M)
```python
MiniMindConfig(
    hidden_size=768,
    num_hidden_layers=16,
    num_attention_heads=12,
    num_key_value_heads=2,  # GQA
    vocab_size=6400,
    max_position_embeddings=8192,
    use_moe=False
)
```

### MiniMind2-Small (26M)
```python
MiniMindConfig(
    hidden_size=512,
    num_hidden_layers=8,
    num_attention_heads=8,
    num_key_value_heads=2,
    vocab_size=6400,
    max_position_embeddings=8192,
    use_moe=False
)
```

### MiniMind2-MoE (145M)
```python
MiniMindConfig(
    hidden_size=640,
    num_hidden_layers=8,
    num_attention_heads=8,
    num_key_value_heads=2,
    vocab_size=6400,
    max_position_embeddings=8192,
    use_moe=True,
    num_experts_per_tok=2,
    n_routed_experts=4,
    n_shared_experts=1
)
```

## 🎯 常见问题

### Q: 如何使用LoRA进行领域适配？
A: 
1. 准备领域数据集（JSONL格式）
2. 运行 `train_lora.py`
3. 使用 `eval_model.py --lora_name xxx` 加载LoRA权重

### Q: 如何支持更长的序列？
A: 
1. 增加 `max_position_embeddings`
2. 启用 `inference_rope_scaling=True` 进行位置外推
3. 使用YaRN方法进行频率缩放

### Q: 如何与第三方工具集成？
A:
1. 使用 `convert_model.py` 转换为Llama格式
2. 支持 `llama.cpp`, `ollama`, `vllm` 等

### Q: 如何进行分布式训练？
A:
```bash
torchrun --nproc_per_node 4 train_pretrain.py
```

## 📖 文件导航

| 需求 | 查看文件 |
|------|--------|
| 理解模型架构 | `../model/model_minimind.py` |
| 准备数据集 | `../dataset/lm_dataset.py` |
| 预训练模型 | `../trainer/train_pretrain.py` |
| 微调模型 | `../trainer/train_full_sft.py` |
| LoRA适配 | `../trainer/train_lora.py` |
| 模型推理 | `../eval_model.py` |
| 部署API | `../scripts/serve_openai_api.py` |
| Web演示 | `../scripts/web_demo.py` |
| 格式转换 | `../scripts/convert_model.py` |

---

**最后更新**: 2025-10-17

