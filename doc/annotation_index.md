# MiniMind 注释索引

快速查找已添加注释的内容。

## 📑 文档导航

| 文档 | 用途 | 适合人群 |
|------|------|--------|
| [quick_reference.md](./quick_reference.md) | 快速参考指南 | 所有人 |
| [comments_summary.md](./comments_summary.md) | 注释总结 | 想了解注释覆盖范围 |
| [annotation_report.md](./annotation_report.md) | 完成报告 | 想了解项目统计 |
| [annotation_index.md](./annotation_index.md) | 本文件 | 快速查找 |

## 🔍 按功能查找

### 模型架构
- **RMSNorm** → `../model/model_minimind.py` 第95-109行
- **RoPE位置编码** → `../model/model_minimind.py` 第112-153行
- **旋转位置嵌入** → `../model/model_minimind.py` 第156-180行
- **GQA注意力** → `../model/model_minimind.py` 第183-236行
- **SwiGLU激活** → `../model/model_minimind.py` 第294-319行
- **MoE门控** → `../model/model_minimind.py` 第322-350行

### 数据处理
- **预训练数据集** → `../dataset/lm_dataset.py` PretrainDataset类
- **SFT数据集** → `../dataset/lm_dataset.py` SFTDataset类
- **DPO数据集** → `../dataset/lm_dataset.py` DPODataset类
- **RLAI数据集** → `../dataset/lm_dataset.py` RLAIFDataset类

### 训练流程
- **预训练** → `../trainer/train_pretrain.py`
  - 学习率调度 → `get_lr()` 函数
  - 训练循环 → `train_epoch()` 函数

- **监督微调** → `../trainer/train_full_sft.py`
  - 学习率调度 → `get_lr()` 函数
  - 训练循环 → `train_epoch()` 函数

- **LoRA微调** → `../trainer/train_lora.py`
  - LoRA应用 → `apply_lora()` 函数
  - 训练循环 → `train_epoch()` 函数

- **DPO训练** → `../trainer/train_dpo.py`
  - 对数概率转换 → `logits_to_probs()` 函数
  - DPO损失 → `dpo_loss()` 函数

### 推理和部署
- **模型评估** → `../eval_model.py`
  - 模型初始化 → `init_model()` 函数
  - 提示词生成 → `get_prompt_datas()` 函数

- **API服务** → `../scripts/serve_openai_api.py`
  - 模型初始化 → `init_model()` 函数
  - 聊天请求 → `ChatRequest` 类
  - 流式输出 → `CustomStreamer` 类

- **Web界面** → `../scripts/web_demo.py`
  - 内容处理 → `process_assistant_content()` 函数

- **API客户端** → `../scripts/chat_openai_api.py`
  - 完整的对话循环实现

### 工具脚本
- **模型转换** → `../scripts/convert_model.py`
  - PyTorch→MiniMind → `convert_torch2transformers_minimind()` 函数
  - PyTorch→Llama → `convert_torch2transformers_llama()` 函数
  - Transformers→PyTorch → `convert_transformers2torch()` 函数

- **分词器训练** → `../scripts/train_tokenizer.py`
  - 分词器训练 → `train_tokenizer()` 函数
  - 分词器评估 → `eval_tokenizer()` 函数

## 🎯 按学习阶段查找

### 初级（理解基础）
1. 阅读 `QUICK_REFERENCE.md` 的"快速开始"部分
2. 查看 `model/model_minimind.py` 中的RMSNorm和RoPE注释
3. 理解 `dataset/lm_dataset.py` 中的数据格式

### 中级（掌握训练）
1. 学习 `trainer/train_pretrain.py` 的完整注释
2. 理解 `trainer/train_full_sft.py` 的训练流程
3. 掌握 `trainer/train_lora.py` 的LoRA实现

### 高级（深入优化）
1. 研究 `trainer/train_dpo.py` 的DPO损失函数
2. 学习 `scripts/convert_model.py` 的模型转换
3. 理解 `scripts/serve_openai_api.py` 的API架构

## 🔑 关键概念速查

| 概念 | 文件 | 行号 | 说明 |
|------|------|------|------|
| RMSNorm | model_minimind.py | 95-109 | 高效的归一化方法 |
| RoPE | model_minimind.py | 112-153 | 旋转位置编码 |
| GQA | model_minimind.py | 183-236 | 分组查询注意力 |
| LoRA | model_lora.py | 1-53 | 低秩适配 |
| DPO | train_dpo.py | 42-60 | 直接偏好优化 |
| BPE | train_tokenizer.py | 15-76 | 字节对编码 |
| ChatML | lm_dataset.py | 94-216 | 对话格式 |
| MoE | model_minimind.py | 322-350 | 混合专家 |

## 💡 常见问题查找

| 问题 | 查看位置 |
|------|--------|
| 如何理解模型架构？ | `model/model_minimind.py` + `QUICK_REFERENCE.md` |
| 如何准备训练数据？ | `dataset/lm_dataset.py` |
| 如何进行预训练？ | `trainer/train_pretrain.py` |
| 如何进行微调？ | `trainer/train_full_sft.py` 或 `trainer/train_lora.py` |
| 如何进行DPO训练？ | `trainer/train_dpo.py` |
| 如何进行模型推理？ | `eval_model.py` |
| 如何部署API服务？ | `scripts/serve_openai_api.py` |
| 如何使用Web界面？ | `scripts/web_demo.py` |
| 如何转换模型格式？ | `scripts/convert_model.py` |
| 如何训练分词器？ | `scripts/train_tokenizer.py` |

## 📊 注释覆盖统计

### 按文件
- ✅ model/model_minimind.py - 150+行注释
- ✅ model/model_lora.py - 80+行注释
- ✅ dataset/lm_dataset.py - 200+行注释
- ✅ eval_model.py - 100+行注释
- ✅ trainer/train_pretrain.py - 120+行注释
- ✅ trainer/train_full_sft.py - 80+行注释
- ✅ trainer/train_lora.py - 60+行注释
- ✅ trainer/train_dpo.py - 100+行注释
- ✅ scripts/serve_openai_api.py - 100+行注释
- ✅ scripts/web_demo.py - 50+行注释
- ✅ scripts/convert_model.py - 120+行注释
- ✅ scripts/chat_openai_api.py - 50+行注释
- ✅ scripts/train_tokenizer.py - 100+行注释

### 总计
- **总文件数**: 13个
- **总注释行数**: 1400+行
- **总代码行数**: 3500+行

## 🚀 快速命令

```bash
# 查看模型架构
cat model/model_minimind.py | grep -A 5 "def\|class"

# 查看数据集定义
cat dataset/lm_dataset.py | grep -A 10 "class.*Dataset"

# 查看训练脚本
cat trainer/train_pretrain.py | grep -A 5 "def train_epoch"

# 查看API服务
cat scripts/serve_openai_api.py | grep -A 5 "def\|class"
```

## 📞 获取帮助

1. **快速查找** → 使用本索引文件
2. **详细说明** → 查看 `COMMENTS_SUMMARY.md`
3. **快速参考** → 查看 `QUICK_REFERENCE.md`
4. **项目统计** → 查看 `ANNOTATION_REPORT.md`
5. **代码注释** → 查看具体的Python文件

---

**最后更新**: 2025-10-17
**版本**: 1.0

