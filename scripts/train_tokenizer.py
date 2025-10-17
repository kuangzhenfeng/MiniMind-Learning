# MiniMind分词器训练脚本
# 使用BPE（Byte Pair Encoding）算法训练分词器
# 支持ChatML格式的特殊token

import random
import json
from tokenizers import (
    decoders,
    models,
    pre_tokenizers,
    trainers,
    Tokenizer,
)
import os

# 设置随机种子以保证可重复性
random.seed(42)


def train_tokenizer():
    """
    训练BPE分词器

    流程：
    1. 从JSONL文件读取文本数据
    2. 使用BPE算法训练分词器
    3. 添加特殊token（ChatML格式）
    4. 保存分词器和配置文件
    """

    def read_texts_from_jsonl(file_path):
        """
        从JSONL文件中读取文本数据

        Args:
            file_path: JSONL文件路径

        Yields:
            每行的'text'字段内容
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                yield data['text']

    # 预训练数据路径
    data_path = '../dataset/pretrain_hq.jsonl'

    # 初始化BPE分词器
    tokenizer = Tokenizer(models.BPE())
    # 使用字节级预分词器（支持多语言）
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    # 定义特殊token（ChatML格式）
    special_tokens = [
        "<|endoftext|>",  # 文本结束标记
        "<|im_start|>",   # 消息开始标记
        "<|im_end|>"      # 消息结束标记
    ]

    # 配置BPE训练器
    trainer = trainers.BpeTrainer(
        vocab_size=6400,  # 词汇表大小
        special_tokens=special_tokens,  # 特殊token必须被包含
        show_progress=True,  # 显示训练进度
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()  # 初始字母表
    )

    # 读取文本数据
    texts = read_texts_from_jsonl(data_path)

    # 训练分词器
    tokenizer.train_from_iterator(texts, trainer=trainer)

    # 设置字节级解码器
    tokenizer.decoder = decoders.ByteLevel()

    # 验证特殊token的索引是否正确
    assert tokenizer.token_to_id("<|endoftext|>") == 0, "endoftext token索引应为0"
    assert tokenizer.token_to_id("<|im_start|>") == 1, "im_start token索引应为1"
    assert tokenizer.token_to_id("<|im_end|>") == 2, "im_end token索引应为2"

    # 保存分词器
    tokenizer_dir = "../model/"
    os.makedirs(tokenizer_dir, exist_ok=True)
    tokenizer.save(os.path.join(tokenizer_dir, "tokenizer.json"))
    tokenizer.model.save("../model/")

    # 创建Transformers兼容的配置文件
    config = {
        # 不自动添加BOS/EOS token
        "add_bos_token": False,
        "add_eos_token": False,
        "add_prefix_space": False,

        # 特殊token定义
        "added_tokens_decoder": {
            "0": {
                "content": "<|endoftext|>",
                "lstrip": False,
                "normalized": False,
                "rstrip": False,
                "single_word": False,
                "special": True
            },
            "1": {
                "content": "<|im_start|>",
                "lstrip": False,
                "normalized": False,
                "rstrip": False,
                "single_word": False,
                "special": True
            },
            "2": {
                "content": "<|im_end|>",
                "lstrip": False,
                "normalized": False,
                "rstrip": False,
                "single_word": False,
                "special": True
            }
        },
        "additional_special_tokens": [],

        # ChatML格式的特殊token
        "bos_token": "<|im_start|>",  # 序列开始
        "eos_token": "<|im_end|>",    # 序列结束
        "pad_token": "<|endoftext|>", # 填充token
        "unk_token": "<|endoftext|>", # 未知token

        # 其他配置
        "clean_up_tokenization_spaces": False,
        "legacy": True,
        "model_max_length": 32768,
        "sp_model_kwargs": {},
        "spaces_between_special_tokens": False,
        "tokenizer_class": "PreTrainedTokenizerFast",

        # ChatML格式的对话模板
        "chat_template": "{% if messages[0]['role'] == 'system' %}{% set system_message = messages[0]['content'] %}{{ '<|im_start|>system\\n' + system_message + '<|im_end|>\\n' }}{% else %}{{ '<|im_start|>system\\nYou are a helpful assistant<|im_end|>\\n' }}{% endif %}{% for message in messages %}{% set content = message['content'] %}{% if message['role'] == 'user' %}{{ '<|im_start|>user\\n' + content + '<|im_end|>\\n<|im_start|>assistant\\n' }}{% elif message['role'] == 'assistant' %}{{ content + '<|im_end|>' + '\\n' }}{% endif %}{% endfor %}"
    }

    # 保存配置文件
    with open(os.path.join(tokenizer_dir, "tokenizer_config.json"), "w", encoding="utf-8") as config_file:
        json.dump(config, config_file, ensure_ascii=False, indent=4)

    print("分词器训练完成并已保存")


def eval_tokenizer():
    """
    评估分词器的性能

    测试内容：
    1. 加载分词器
    2. 应用ChatML格式模板
    3. 验证编码/解码的一致性
    4. 检查词汇表大小
    """
    from transformers import AutoTokenizer

    # 加载预训练的分词器
    tokenizer = AutoTokenizer.from_pretrained("../model/")

    # 测试对话消息
    messages = [
        {"role": "system", "content": "你是一个优秀的聊天机器人，总是给我正确的回应！"},
        {"role": "user", "content": '你来自哪里？'},
        {"role": "assistant", "content": '我来自地球'}
    ]

    # 应用ChatML格式模板
    new_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False
    )
    print("格式化后的提示词：")
    print(new_prompt)

    # 获取实际词汇表长度（包括特殊符号）
    actual_vocab_size = len(tokenizer)
    print(f'分词器实际词表长度：{actual_vocab_size}')

    # 编码文本
    model_inputs = tokenizer(new_prompt)
    print(f'编码后的token数量：{len(model_inputs["input_ids"])}')

    # 解码验证
    input_ids = model_inputs['input_ids']
    response = tokenizer.decode(input_ids, skip_special_tokens=False)
    print(f'编码-解码一致性检查：{response == new_prompt}')


def main():
    """
    主函数：训练并评估分词器
    """
    # 训练分词器
    train_tokenizer()
    # 评估分词器
    eval_tokenizer()


if __name__ == '__main__':
    main()
