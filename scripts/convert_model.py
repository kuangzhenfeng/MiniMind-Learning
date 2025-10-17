# MiniMind模型格式转换脚本
# 支持PyTorch格式和Transformers格式之间的相互转换
# 支持MiniMind原生格式和Llama兼容格式

import os
import sys

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import warnings
from transformers import AutoTokenizer, AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

warnings.filterwarnings('ignore', category=UserWarning)


def convert_torch2transformers_minimind(torch_path, transformers_path, dtype=torch.bfloat16):
    """
    将PyTorch格式的MiniMind模型转换为Transformers格式

    此函数用于转换MiniMind原生格式的模型，包括MoE模型
    转换后的模型可以使用AutoModelForCausalLM加载

    Args:
        torch_path: PyTorch模型权重文件路径
        transformers_path: 输出的Transformers格式模型目录
        dtype: 模型权重的数据类型（默认bfloat16）
    """
    # 注册MiniMind模型类到AutoModel
    MiniMindConfig.register_for_auto_class()
    MiniMindForCausalLM.register_for_auto_class("AutoModelForCausalLM")

    # 创建模型实例
    lm_model = MiniMindForCausalLM(lm_config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载PyTorch权重
    state_dict = torch.load(torch_path, map_location=device)
    lm_model.load_state_dict(state_dict, strict=False)

    # 转换模型权重精度
    lm_model = lm_model.to(dtype)

    # 计算并打印模型参数量
    model_params = sum(p.numel() for p in lm_model.parameters() if p.requires_grad)
    print(f'模型参数: {model_params / 1e6} 百万 = {model_params / 1e9} B (Billion)')

    # 保存为Transformers格式
    lm_model.save_pretrained(transformers_path, safe_serialization=False)

    # 保存分词器
    tokenizer = AutoTokenizer.from_pretrained('../model/')
    tokenizer.save_pretrained(transformers_path)
    print(f"模型已保存为 Transformers-MiniMind 格式: {transformers_path}")


def convert_torch2transformers_llama(torch_path, transformers_path, dtype=torch.bfloat16):
    """
    将PyTorch格式的MiniMind模型转换为Llama兼容格式

    此函数将MiniMind模型转换为LlamaForCausalLM格式
    这样可以与第三方生态（如llama.cpp、ollama等）兼容

    Args:
        torch_path: PyTorch模型权重文件路径
        transformers_path: 输出的Transformers格式模型目录
        dtype: 模型权重的数据类型（默认bfloat16）
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state_dict = torch.load(torch_path, map_location=device)

    # 创建Llama配置，映射MiniMind配置参数
    llama_config = LlamaConfig(
        vocab_size=lm_config.vocab_size,
        hidden_size=lm_config.hidden_size,
        intermediate_size=64 * ((int(lm_config.hidden_size * 8 / 3) + 64 - 1) // 64),
        num_hidden_layers=lm_config.num_hidden_layers,
        num_attention_heads=lm_config.num_attention_heads,
        num_key_value_heads=lm_config.num_key_value_heads,
        max_position_embeddings=lm_config.max_seq_len,
        rms_norm_eps=lm_config.rms_norm_eps,
        rope_theta=lm_config.rope_theta,
    )

    # 创建Llama模型并加载权重
    llama_model = LlamaForCausalLM(llama_config)
    llama_model.load_state_dict(state_dict, strict=False)

    # 转换模型权重精度
    llama_model = llama_model.to(dtype)

    # 保存为Transformers格式
    llama_model.save_pretrained(transformers_path)

    # 计算并打印模型参数量
    model_params = sum(p.numel() for p in llama_model.parameters() if p.requires_grad)
    print(f'模型参数: {model_params / 1e6} 百万 = {model_params / 1e9} B (Billion)')

    # 保存分词器
    tokenizer = AutoTokenizer.from_pretrained('../model/')
    tokenizer.save_pretrained(transformers_path)
    print(f"模型已保存为 Transformers-Llama 格式: {transformers_path}")


def convert_transformers2torch(transformers_path, torch_path):
    """
    将Transformers格式的模型转换为PyTorch格式

    Args:
        transformers_path: Transformers格式模型目录
        torch_path: 输出的PyTorch权重文件路径
    """
    # 从Transformers格式加载模型
    model = AutoModelForCausalLM.from_pretrained(transformers_path, trust_remote_code=True)
    # 保存为PyTorch格式
    torch.save(model.state_dict(), torch_path)
    print(f"模型已保存为 PyTorch 格式: {torch_path}")



if __name__ == '__main__':
    """
    主函数：执行模型格式转换

    使用说明：
    1. 修改lm_config以匹配要转换的模型配置
    2. 修改torch_path指向PyTorch权重文件
    3. 修改transformers_path指向输出目录
    4. 根据需要选择转换函数：
       - convert_torch2transformers_minimind: 转换为MiniMind格式
       - convert_torch2transformers_llama: 转换为Llama兼容格式
       - convert_transformers2torch: 反向转换
    """
    # 创建模型配置（需要与原始模型配置一致）
    lm_config = MiniMindConfig(hidden_size=768, num_hidden_layers=16, max_seq_len=8192, use_moe=False)

    # PyTorch权重文件路径
    torch_path = f"../out/full_sft_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}.pth"

    # Transformers格式输出目录
    transformers_path = '../MiniMind2'

    # 执行转换：PyTorch -> Transformers-MiniMind格式
    convert_torch2transformers_minimind(torch_path, transformers_path)

    # 可选：反向转换（Transformers -> PyTorch）
    # convert_transformers2torch(transformers_path, torch_path)
