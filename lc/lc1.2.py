
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# 初始化ChatOllama实例
chat_model = ChatOllama(
    model="deepseek-r1:1.5b",
    temperature=0.7,
    top_p=0.9,
    repeat_penalty=1.1
)

# 创建聊天提示模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个乐于助人的AI助手"),
    ("human", "{input}")
])

# 构建聊天链
chain = prompt | chat_model

# 单次对话示例
response = chain.invoke({"input": "如何学习机器学习？"})
print(response.content)

# 流式对话示例
print("\n流式输出：")
for chunk in chain.stream({"input": "解释神经网络的工作原理"}):
    print(chunk.content, end="", flush=True)
