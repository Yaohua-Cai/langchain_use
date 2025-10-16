from langchain_community.chat_models import ChatOpenAI
from langchain_community.llms import Ollama
from langchain_core.callbacks import StreamingStdOutCallbackHandler
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 初始化本地Ollama的deepseek-r1:7b模型
# llm = Ollama(model="deepseek-r1:7b", temperature=0.7)
llm = ChatOpenAI(
    model="glm-4.5",  # 指定使用GLM-4.5模型
    temperature=0.7,  # 控制生成随机性(0-1,越大越有创意)
    streaming=True,  # 启用流式输出模式
    callbacks=[StreamingStdOutCallbackHandler()],  # 添加标准输出回调
    openai_api_key="d90cfa3a4eb44f06a84cee2633b8e0d0.k0PZlZEbz3InOqPd",  # 替换为实际API密钥
    openai_api_base="https://open.bigmodel.cn/api/paas/v4/"  # GLM专用API端点
)

# 定义思维链(CoT)提示模板
cot_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个善于进行逐步推理的AI助手。请按照思维链(Chain-of-Thought)的方式回答问题。"),
    ("human", "{question}")
])

# 构建思维链推理流程
chain = cot_prompt | llm | StrOutputParser()

# 示例问题
question = "如果小明有3个苹果，小红给了他2个，然后他吃掉了1个，最后还剩下多少个苹果？"

# 执行思维链推理
response = chain.invoke({"question": question})
print("思维链推理结果:")
print(response)
