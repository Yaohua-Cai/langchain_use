# coding: utf-8
# 指定文件编码为UTF-8，确保支持中文

# 从langchain_core.prompts模块导入ChatPromptTemplate类
# ChatPromptTemplate用于构建聊天式提示模板
from langchain_core.prompts import ChatPromptTemplate

# 从langchain_core.output_parsers模块导入StrOutputParser类
# StrOutputParser用于将模型输出解析为字符串格式
from langchain_core.output_parsers import StrOutputParser

# 从langchain_community.chat_models模块导入ChatOllama类
# ChatOllama是用于与Ollama模型交互的聊天模型类
from langchain_community.chat_models import ChatOllama

# 定义系统提示模板字符串
# 这个模板指定了模型应该扮演的角色(资深金融博主)和任务要求(生成140字左右的微博帖文)
# template = """请扮演一位资深的金融博主，您将负责为用户生成适合在微博发送的中文帖文。
# 请把用户输入的内容扩展成 140 字左右的文字，并加上适当的 emoji 使内容引人入胜并专业。"""
template = """请扮演一位pytorch专家，请按照用户要求给出专业的pytorch建议"""

# 使用ChatPromptTemplate.from_messages方法创建提示模板
# 参数是一个消息列表，包含系统消息(角色设定)和用户消息(占位符{input})
prompt = ChatPromptTemplate.from_messages([("system", template), ("human", "{input}")])

# 创建ChatOllama模型实例
# 指定使用的模型为"deepseek-r1:1.5b"
# model = ChatOllama(model="deepseek-r1:7b")
model = ChatOllama(model="deepseek-r1:1.5b")

# 构建处理链(pipeline)
# 使用|操作符将三个组件连接起来：
# 1. prompt(提示模板) → 2. model(语言模型) → 3. StrOutputParser(输出解析器)
chain = prompt | model | StrOutputParser()

# 通过 LCEL 构建调用链并执行得到文本输出
# 调用处理链并传入用户输入
# invoke方法执行链式处理，输入是一个字典，包含"input"键和对应的值
x = chain.invoke({ "input": "给我一个全连接神经网络的范例"})

# 打印处理后的结果
print(x)