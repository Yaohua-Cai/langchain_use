# 导入ChatOpenAI类 - LangChain对OpenAI API的封装
from langchain_openai import ChatOpenAI

# 导入流式输出回调处理器 - 实现实时流式输出功能
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

# 导入消息类型 - 用于构建用户消息
from langchain.schema import HumanMessage

# 创建配置了流式输出的LLM实例
llm = ChatOpenAI(
    model="glm-4.5",  # 指定使用的语言模型为GLM-4.5
    openai_api_key="d90cfa3a4eb44f06a84cee2633b8e0d0.k0PZlZEbz3InOqPd",  # API密钥(示例值，实际使用时需替换)
    openai_api_base="https://open.bigmodel.cn/api/paas/v4/",  # GLM API接入点
    streaming=True,  # 启用流式传输模式(逐块接收响应)
    callbacks=[StreamingStdOutCallbackHandler()]  # 添加流式输出回调处理器
)

# 创建用户消息并发送到大语言模型
response = llm([  # 调用LLM的__call__方法
    HumanMessage(  # 构建人类用户消息对象
        content="写一首关于上海夏天的诗"  # 消息内容：要求写诗的提示
    )
])