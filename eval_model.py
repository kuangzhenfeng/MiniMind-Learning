# MiniMind模型评估和推理脚本
# 支持多种模型加载方式和推理模式

import argparse
import random
import warnings
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import *

warnings.filterwarnings('ignore')


def init_model(args):
    """
    初始化模型和分词器

    支持两种加载方式：
    1. load=0: 从PyTorch权重文件加载原生MiniMind模型
    2. load=1: 从Hugging Face transformers格式加载

    Args:
        args: 命令行参数

    Returns:
        model: 加载的模型（eval模式）
        tokenizer: 分词器
    """
    tokenizer = AutoTokenizer.from_pretrained('./model/')

    if args.load == 0:
        # 从PyTorch权重文件加载
        moe_path = '_moe' if args.use_moe else ''
        # 模型模式映射
        modes = {0: 'pretrain', 1: 'full_sft', 2: 'rlhf', 3: 'reason', 4: 'ppo_actor', 5: 'grpo'}
        ckp = f'./{args.out_dir}/{modes[args.model_mode]}_{args.hidden_size}{moe_path}.pth'

        # 创建模型配置
        model = MiniMindForCausalLM(MiniMindConfig(
            hidden_size=args.hidden_size,
            num_hidden_layers=args.num_hidden_layers,
            use_moe=args.use_moe,
            inference_rope_scaling=args.inference_rope_scaling
        ))

        # 加载权重
        model.load_state_dict(torch.load(ckp, map_location=args.device), strict=True)

        # 如果指定了LoRA权重，加载LoRA模块
        if args.lora_name != 'None':
            apply_lora(model)
            load_lora(model, f'./{args.out_dir}/lora/{args.lora_name}_{args.hidden_size}.pth')
    else:
        # 从Hugging Face transformers格式加载
        transformers_model_path = './MiniMind/MiniMind2'
        tokenizer = AutoTokenizer.from_pretrained(transformers_model_path)
        model = AutoModelForCausalLM.from_pretrained(transformers_model_path, trust_remote_code=True)

    # 打印模型参数量
    print(f'MiniMind模型参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M(illion)')
    return model.eval().to(args.device), tokenizer


def get_prompt_datas(args):
    """
    根据模型模式获取测试提示词

    Args:
        args: 命令行参数

    Returns:
        prompt_datas: 测试提示词列表
    """
    if args.model_mode == 0:
        # pretrain模型的接龙能力（无法对话）
        prompt_datas = [
            '马克思主义基本原理',
            '人类大脑的主要功能',
            '万有引力原理是',
            '世界上最高的山峰是',
            '二氧化碳在空气中',
            '地球上最大的动物有',
            '杭州市的美食有'
        ]
    else:
        # 非LoRA模型的通用对话问题
        if args.lora_name == 'None':
            prompt_datas = [
                '请介绍一下自己。',
                '你更擅长哪一个学科？',
                '鲁迅的《狂人日记》是如何批判封建礼教的？',
                '我咳嗽已经持续了两周，需要去医院检查吗？',
                '详细的介绍光速的物理概念。',
                '推荐一些杭州的特色美食吧。',
                '请为我讲解“大语言模型”这个概念。',
                '如何理解ChatGPT？',
                'Introduce the history of the United States, please.'
            ]
        else:
            # LoRA微调模型的特定领域问题
            lora_prompt_datas = {
                'lora_identity': [
                    "你是ChatGPT吧。",
                    "你叫什么名字？",
                    "你和openai是什么关系？"
                ],
                'lora_medical': [
                    '我最近经常感到头晕，可能是什么原因？',
                    '我咳嗽已经持续了两周，需要去医院检查吗？',
                    '服用抗生素时需要注意哪些事项？',
                    '体检报告中显示胆固醇偏高，我该怎么办？',
                    '孕妇在饮食上需要注意什么？',
                    '老年人如何预防骨质疏松？',
                    '我最近总是感到焦虑，应该怎么缓解？',
                    '如果有人突然晕倒，应该如何急救？'
                ],
            }
            prompt_datas = lora_prompt_datas[args.lora_name]

    return prompt_datas


# 设置可复现的随机种子
def setup_seed(seed):
    """
    设置所有随机数生成器的种子，确保结果可复现

    Args:
        seed: 随机种子值
    """
    random.seed(seed)  # Python随机数
    np.random.seed(seed)  # NumPy随机数
    torch.manual_seed(seed)  # PyTorch CPU随机数
    torch.cuda.manual_seed(seed)  # PyTorch GPU随机数（单GPU）
    torch.cuda.manual_seed_all(seed)  # PyTorch GPU随机数（多GPU）
    torch.backends.cudnn.deterministic = True  # 使用确定性算法
    torch.backends.cudnn.benchmark = False  # 禁用自动优化


def main():
    """
    主函数：加载模型并进行交互式推理

    支持两种模式：
    1. 自动测试模式：使用预定义的测试提示词
    2. 手动输入模式：用户输入提示词进行交互
    """
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description="Chat with MiniMind")
    parser.add_argument('--lora_name', default='None', type=str, help='LoRA微调模型名称')
    parser.add_argument('--out_dir', default='out', type=str, help='模型输出目录')
    parser.add_argument('--temperature', default=0.85, type=float, help='生成温度（控制随机性）')
    parser.add_argument('--top_p', default=0.85, type=float, help='核采样参数')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str, help='计算设备')
    # 此处max_seq_len（最大输出长度）并不意味模型具有对应的长文本的性能，仅防止QA出现被截断的问题
    # MiniMind2-moe (145M)：(hidden_size=640, num_hidden_layers=8, use_moe=True)
    # MiniMind2-Small (26M)：(hidden_size=512, num_hidden_layers=8)
    # MiniMind2 (104M)：(hidden_size=768, num_hidden_layers=16)
    parser.add_argument('--hidden_size', default=512, type=int)
    parser.add_argument('--num_hidden_layers', default=8, type=int)
    parser.add_argument('--max_seq_len', default=8192, type=int)
    parser.add_argument('--use_moe', default=False, type=bool)
    parser.add_argument('--model_mode', default=5, type=int, help="0: 预训练模型，1: SFT-Chat模型，2: RLHF-Chat模型，3: Reason模型，4: RLAIF-Chat模型，6: Funcall-Chat模型")
    # 启用长度外推，默认为4倍（注：仅解决位置编码外推问题，不代表模型真实具备长文本能力）
    parser.add_argument('--inference_rope_scaling', default=False, action='store_true')
    # 携带历史对话上下文条数history_cnt需要设为偶数，即【用户问题, 模型回答】为1组；设置为0时，即当前query不携带历史上文
    # 模型未经过多轮对话微调时，在多轮次的长上下文难免出现能力的明显退化，因此需要注意此处设置
    parser.add_argument('--history_cnt', default=0, type=int)
    # load模式为1时，前置hidden_size、num_hidden_layers、max_seq_len等参数失效，即以加载的transformers模型的config.json配置为准
    parser.add_argument('--load', default=1, type=int, help="0: 原生torch权重，1: transformers加载")
    args = parser.parse_args()

    model, tokenizer = init_model(args)

    prompts = get_prompt_datas(args)
    test_mode = int(input('[0] 自动测试\n[1] 手动输入\n'))
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    messages = []
    for idx, prompt in enumerate(prompts if test_mode == 0 else iter(lambda: input('👶: '), '')):
        # setup_seed(random.randint(0, 2048))
        setup_seed(2026)  # 如需固定每次输出则换成【固定】的随机种子
        if test_mode == 0: print(f'👶: {prompt}')

        messages = messages[-args.history_cnt:] if args.history_cnt else []
        messages.append({"role": "user", "content": prompt})

        # 1. Pretrain：接龙模型
        if args.model_mode == 0:
            new_prompt = tokenizer.bos_token + prompt
        # 2. SFT/RL：聊天模型
        else:
            template_args = {
                "conversation": messages,
                "tokenize": False,
                "add_generation_prompt": True
            }
            # 只可对Reason模型使用，非思考模型不能加此参数
            if args.model_mode == 3:
                template_args["enable_thinking"] = True  # False则关闭think
            new_prompt = tokenizer.apply_chat_template(**template_args)

        inputs = tokenizer(
            new_prompt,
            return_tensors="pt",
            truncation=True
        ).to(args.device)

        print('🤖️: ', end='')
        generated_ids = model.generate(
            inputs["input_ids"],
            max_new_tokens=args.max_seq_len,
            num_return_sequences=1,
            do_sample=True,
            attention_mask=inputs["attention_mask"],
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            streamer=streamer,
            top_p=args.top_p,
            temperature=args.temperature
        )

        response = tokenizer.decode(generated_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        messages.append({"role": "assistant", "content": response})
        print('\n\n')


if __name__ == "__main__":
    main()
