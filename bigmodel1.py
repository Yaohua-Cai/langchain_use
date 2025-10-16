# 从langchain_openai库导入ChatOpenAI类
# 这是LangChain提供的与OpenAI兼容的聊天模型接口
from langchain_openai import ChatOpenAI

# 从langchain.schema模块导入HumanMessage和SystemMessage类
# 这些类用于构建聊天消息的结构
from langchain.schema import HumanMessage, SystemMessage
import os

# 初始化ChatGLM模型（包含API Key）
# 创建智谱AI LLM实例
# 使用ChatOpenAI类实例化一个聊天模型对象
llm = ChatOpenAI(
    # temperature参数控制生成文本的随机性
    # 值范围0-1，0.6表示中等创造性
    temperature=0.6,

    # model参数指定使用的模型名称
    # 这里使用的是智谱AI的"glm-4.5"模型
    model="glm-4.5",

    # openai_api_key参数设置API密钥
    # 实际使用时需要替换为有效的API密钥
    openai_api_key=os.environ.get("Zhipu_API_KEY"),

    # openai_api_base参数设置API的基础URL
    # 这里指向智谱AI的API端点
    openai_api_base="https://open.bigmodel.cn/api/paas/v4/"
)

# 创建消息列表
# 这是一个包含系统消息和用户消息的对话历史
messages = [
    # SystemMessage定义AI助手的角色和初始指令
    # content参数设置系统消息内容
    SystemMessage(content="你是一个有用的AI助手"),

    # HumanMessage代表用户输入的消息
    # content参数包含用户的问题
    HumanMessage(content="请介绍一下人工智能的发展历程")
]

# 调用模型进行推理
# 将messages列表传递给llm对象进行预测
response = llm(messages)

# 打印模型的响应内容
# response.content包含模型生成的回答
print(response.content)