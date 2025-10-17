# MiniMind OpenAI API客户端
# 通过OpenAI兼容的API与MiniMind模型进行交互
# 支持流式输出和对话历史管理

from openai import OpenAI

# 初始化OpenAI客户端
# 连接到本地运行的MiniMind API服务
client = OpenAI(
    api_key="ollama",  # API密钥（可自定义）
    base_url="http://127.0.0.1:8998/v1"  # API服务地址
)

# 配置参数
stream = True  # 是否使用流式输出
conversation_history_origin = []  # 原始对话历史（用于重置）
conversation_history = conversation_history_origin.copy()  # 当前对话历史
history_messages_num = 2  # 保留的历史消息数（设置为偶数Q+A对，0表示无历史）

# 主对话循环
while True:
    # 获取用户输入
    query = input('[Q]: ')

    # 将用户消息添加到对话历史
    conversation_history.append({"role": "user", "content": query})

    # 调用API获取回复
    response = client.chat.completions.create(
        model="minimind",  # 模型名称
        messages=conversation_history[-history_messages_num:],  # 只发送最近的历史消息
        stream=stream  # 是否流式输出
    )

    # 处理响应
    if not stream:
        # 非流式模式：直接获取完整回复
        assistant_res = response.choices[0].message.content
        print('[A]: ', assistant_res)
    else:
        # 流式模式：逐块输出回复
        print('[A]: ', end='')
        assistant_res = ''
        for chunk in response:
            # 输出流中的内容
            content = chunk.choices[0].delta.content or ""
            print(content, end="")
            assistant_res += content

    # 将助手回复添加到对话历史
    conversation_history.append({"role": "assistant", "content": assistant_res})
    print('\n\n')
