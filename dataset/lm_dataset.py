# 语言模型数据集模块
# 包含预训练、监督微调、DPO和RLHF等不同训练阶段的数据集类

import json
import random
import re

import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch
from sklearn.model_selection import train_test_split
import os
import ast

# 禁用tokenizer的并行处理以避免警告
os.environ["TOKENIZERS_PARALLELISM"] = "false"


class PretrainDataset(Dataset):
    """
    预训练数据集

    用于语言模型的预训练阶段，进行因果语言建模（Causal Language Modeling）
    任务：给定前n个token，预测第n+1个token

    数据格式：JSONL文件，每行包含一个JSON对象，其中有'text'字段
    """
    def __init__(self, data_path, tokenizer, max_length=512):
        """
        Args:
            data_path: 数据文件路径（JSONL格式）
            tokenizer: 分词器
            max_length: 最大序列长度，默认512
        """
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self.load_data(data_path)

    def load_data(self, path):
        """
        从JSONL文件加载数据

        Args:
            path: 文件路径

        Returns:
            samples: 数据列表
        """
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                data = json.loads(line.strip())
                samples.append(data)
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        """
        获取单个样本

        Returns:
            X: 输入token序列（去掉最后一个token）
            Y: 目标token序列（去掉第一个token）
            loss_mask: 损失掩码（标记哪些位置需要计算损失）
        """
        sample = self.samples[index]

        # 使用tokenizer对文本进行编码
        encoding = self.tokenizer(
            str(sample['text']),
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        input_ids = encoding.input_ids.squeeze()
        # 损失掩码：标记非padding位置
        loss_mask = (input_ids != self.tokenizer.pad_token_id)

        # 构建因果语言建模的输入输出对
        # X: [token_0, token_1, ..., token_{n-1}]
        # Y: [token_1, token_2, ..., token_n]
        X = torch.tensor(input_ids[:-1], dtype=torch.long)
        Y = torch.tensor(input_ids[1:], dtype=torch.long)
        # 对齐损失掩码到预测位置
        loss_mask = torch.tensor(loss_mask[1:], dtype=torch.long)
        return X, Y, loss_mask


class SFTDataset(Dataset):
    """
    监督微调（SFT）数据集

    用于指令微调阶段，使模型学会按照指令进行对话

    特点：
    - 使用ChatML格式的对话数据
    - 只在助手回复部分计算损失（用户输入部分不计算损失）
    - 支持多轮对话

    数据格式：JSONL文件，每行包含conversations字段，是一个对话列表
    """
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        """
        Args:
            jsonl_path: 数据文件路径（JSONL格式）
            tokenizer: 分词器
            max_length: 最大序列长度，默认1024
        """
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self.load_data(jsonl_path)
        # 获取助手开始和结束标记的token ID
        self.bos_id = tokenizer('<|im_start|>assistant', add_special_tokens=False).input_ids
        self.eos_id = tokenizer('<|im_end|>', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    def load_data(self, path):
        """从JSONL文件加载数据"""
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                data = json.loads(line.strip())
                samples.append(data)
        return samples

    def _create_chat_prompt(self, conversations):
        """
        构建符合ChatML格式的对话提示

        ChatML格式示例：
        <|im_start|>user
        用户问题
        <|im_end|>
        <|im_start|>assistant
        助手回答
        <|im_end|>
        """
        messages = []
        for i, turn in enumerate(conversations):
            # 奇数轮是用户，偶数轮是助手
            role = 'user' if i % 2 == 0 else 'assistant'
            messages.append({"role": role, "content": turn['content']})
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )

    def _generate_loss_mask(self, input_ids):
        """
        生成损失掩码

        只在助手回复部分（<|im_start|>assistant ... <|im_end|>）计算损失
        用户输入部分的损失掩码为0

        Args:
            input_ids: token ID列表

        Returns:
            loss_mask: 损失掩码列表，1表示计算损失，0表示不计算
        """
        loss_mask = [0] * len(input_ids)
        i = 0
        while i < len(input_ids):
            # 查找助手开始标记
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                # 助手回复从bos_id之后开始
                start = i + len(self.bos_id)
                end = start
                # 查找助手结束标记
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                # 标记助手回复部分为1（计算损失）
                for j in range(start + 1, min(end + len(self.eos_id) + 1, self.max_length)):
                    loss_mask[j] = 1
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return loss_mask

    def __getitem__(self, index):
        """
        获取单个样本

        Returns:
            X: 输入token序列
            Y: 目标token序列
            loss_mask: 损失掩码
        """
        sample = self.samples[index]
        # 构建对话提示
        prompt = self._create_chat_prompt(sample['conversations'])
        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        # 填充到最大长度
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))

        # 生成动态损失掩码
        loss_mask = self._generate_loss_mask(input_ids)

        # 构建训练数据
        X = torch.tensor(input_ids[:-1], dtype=torch.long)
        Y = torch.tensor(input_ids[1:], dtype=torch.long)
        # 对齐损失掩码到预测位置
        loss_mask = torch.tensor(loss_mask[1:], dtype=torch.long)

        return X, Y, loss_mask


class DPODataset(Dataset):
    """
    DPO（Direct Preference Optimization）数据集

    用于直接偏好优化训练，使模型学会区分好的和坏的回答

    特点：
    - 每个样本包含一对回答：chosen（好的）和rejected（坏的）
    - 模型需要学会给chosen更高的概率，给rejected更低的概率
    - 不需要显式的奖励模型

    数据格式：JSONL文件，每行包含chosen和rejected字段
    """
    def __init__(self, file_path, tokenizer, max_length=4096):
        """
        Args:
            file_path: 数据文件路径（JSONL格式）
            tokenizer: 分词器
            max_length: 最大序列长度，默认4096
        """
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        # 获取助手开始和结束标记的token ID
        self.bos_id = tokenizer('<|im_start|>assistant', add_special_tokens=False).input_ids
        self.eos_id = tokenizer('<|im_end|>', add_special_tokens=False).input_ids

        # 加载数据
        with open(file_path, 'r', encoding='utf-8') as f:
            self.data = []
            for line in f:
                line = line.strip()
                obj = json.loads(line)
                self.data.append(obj)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        """
        获取单个样本

        Returns:
            字典包含：
            - x_chosen, y_chosen, mask_chosen: 好的回答的输入、目标和掩码
            - x_rejected, y_rejected, mask_rejected: 坏的回答的输入、目标和掩码
        """
        item = self.data[index]
        # chosen和rejected都是对话列表，包含role和content
        chosen = item['chosen']
        rejected = item['rejected']

        # 使用tokenizer的chat template格式化对话
        chosen_prompt = self.tokenizer.apply_chat_template(
            chosen, tokenize=False, add_generation_prompt=False
        )
        rejected_prompt = self.tokenizer.apply_chat_template(
            rejected, tokenize=False, add_generation_prompt=False
        )

        # 编码chosen和rejected的对话
        chosen_encoding = self.tokenizer(
            chosen_prompt, truncation=True, max_length=self.max_length, padding='max_length'
        )
        rejected_encoding = self.tokenizer(
            rejected_prompt, truncation=True, max_length=self.max_length, padding='max_length'
        )

        # 获取token IDs和损失掩码
        chosen_input_ids = chosen_encoding['input_ids']
        chosen_loss_mask = self._generate_loss_mask(chosen_input_ids)

        rejected_input_ids = rejected_encoding['input_ids']
        rejected_loss_mask = self._generate_loss_mask(rejected_input_ids)

        # 构建训练数据对
        x_chosen = torch.tensor(chosen_input_ids[:-1], dtype=torch.long)
        y_chosen = torch.tensor(chosen_input_ids[1:], dtype=torch.long)
        mask_chosen = torch.tensor(chosen_loss_mask[1:], dtype=torch.long)

        x_rejected = torch.tensor(rejected_input_ids[:-1], dtype=torch.long)
        y_rejected = torch.tensor(rejected_input_ids[1:], dtype=torch.long)
        mask_rejected = torch.tensor(rejected_loss_mask[1:], dtype=torch.long)

        return {
            'x_chosen': x_chosen,
            'y_chosen': y_chosen,
            'mask_chosen': mask_chosen,
            'x_rejected': x_rejected,
            'y_rejected': y_rejected,
            'mask_rejected': mask_rejected
        }

    def _generate_loss_mask(self, input_ids):
        """
        生成损失掩码（只在助手回复部分计算损失）

        Args:
            input_ids: token ID列表

        Returns:
            loss_mask: 损失掩码列表
        """
        loss_mask = [0] * len(input_ids)
        i = 0
        while i < len(input_ids):
            # 查找助手开始标记
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                # 查找助手结束标记
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                # 标记助手回复部分为1
                for j in range(start + 1, min(end + len(self.eos_id) + 1, self.max_length)):
                    loss_mask[j] = 1
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return loss_mask


class RLAIFDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self.load_data(jsonl_path)
        self.bos_id = tokenizer('<|im_start|>assistant', add_special_tokens=False).input_ids
        self.eos_id = tokenizer('<|im_end|>', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    def load_data(self, path):
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                data = json.loads(line.strip())
                samples.append(data)
        return samples

    def _create_chat_prompt(self, conversations):
        """构建符合ChatML格式的对话"""
        messages = []
        answer = ''
        for i, turn in enumerate(conversations):
            role = 'user' if i % 2 == 0 else 'assistant'
            messages.append({"role": role, "content": turn['content']})
            answer = turn['content']
        return self.tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True
        ), answer

    def __getitem__(self, index):
        sample = self.samples[index]
        # 构建对话提示
        prompt, answer = self._create_chat_prompt(sample['conversations'])

        return {
            'prompt': prompt,
            'answer': answer
        }


if __name__ == "__main__":
    pass
