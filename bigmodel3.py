# 导入ChatOpenAI类 - 用于与OpenAI兼容的聊天模型交互
from langchain_openai import ChatOpenAI

# 从langchain.prompts模块导入多个模板类
from langchain.prompts import (
    ChatPromptTemplate,  # 聊天提示模板基类
    MessagesPlaceholder,  # 用于在对话中插入历史消息占位符
    SystemMessagePromptTemplate,  # 系统消息模板
    HumanMessagePromptTemplate  # 用户消息模板
)

# 导入LLMChain - 语言模型链基础类
from langchain.chains import LLMChain

# 导入ConversationBufferMemory - 对话记忆存储类
from langchain.memory import ConversationBufferMemory


# 创建ChatOpenAI实例(配置智谱AI的GLM模型)
llm = ChatOpenAI(
    temperature=0.6,  # 控制生成随机性(0-1)，0.6表示中等创造性
    model="glm-4.5",  # 指定使用智谱AI的glm-4.5模型
    openai_api_key="d90cfa3a4eb44f06a84cee2633b8e0d0.k0PZlZEbz3InOqPd",  # API密钥(实际使用时需替换)
    openai_api_base="https://open.bigmodel.cn/api/paas/v4/"  # 智谱API端点
)

# 构建多角色对话提示模板
prompt = ChatPromptTemplate(
    messages=[
        # 系统消息模板 - 定义AI角色
        SystemMessagePromptTemplate.from_template(
            "作为一名nice的金融学专家."
        ),

        # 历史消息占位符 - 将在此处插入对话历史
        MessagesPlaceholder(variable_name="chat_history"),

        # 用户消息模板 - {question}将被用户问题替换
        HumanMessagePromptTemplate.from_template("{question}")
    ]
)

# 初始化对话记忆缓冲区
memory = ConversationBufferMemory(
    memory_key="chat_history",  # 记忆存储的键名(需与占位符variable_name一致)
    return_messages=True  # 以消息对象形式返回历史(而非纯文本)
)

# 构建LLM对话链
conversation = LLMChain(
    llm=llm,  # 绑定之前创建的LLM实例
    prompt=prompt,  # 使用配置好的提示模板
    verbose=True,  # 启用详细日志输出(调试用)
    memory=memory  # 绑定记忆系统
)


# 第一次对话调用
response1 = conversation.invoke({"question": "讲解博弈论"})  # 传入用户问题
print("AI:", response1['text'])  # 打印AI响应文本

# 第二次对话调用(会自动包含历史上下文)
response2 = conversation.invoke({"question": "讲解囚徒困境"})
print("AI:", response2['text'])