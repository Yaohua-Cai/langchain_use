# 从langchain.prompts模块导入ChatPromptTemplate类
# 用于创建和管理聊天式提示模板
from langchain.prompts import ChatPromptTemplate

# 从langchain_openai库导入ChatOpenAI类
# 提供与OpenAI兼容的聊天模型接口
from langchain_openai import ChatOpenAI

# 创建LLM（大语言模型）实例
# 使用ChatOpenAI类初始化一个聊天模型对象
llm = ChatOpenAI(
    # model参数指定使用的模型名称
    # 这里使用的是智谱AI的"glm-4.5"模型
    model="glm-4.5",

    # openai_api_key参数设置API密钥
    # 实际使用时需要替换为有效的API密钥
    openai_api_key="d90cfa3a4eb44f06a84cee2633b8e0d0.k0PZlZEbz3InOqPd",

    # openai_api_base参数设置API的基础URL
    # 这里指向智谱AI的API端点
    openai_api_base="https://open.bigmodel.cn/api/paas/v4/"
)

# 创建提示模板
# 使用ChatPromptTemplate.from_messages方法构建多角色对话模板
prompt = ChatPromptTemplate.from_messages([
    # 第一个元组定义系统消息
    # "system"表示系统角色，后面是模板内容
    # {domain}是一个变量占位符，将在运行时被替换
    ("system", "你是一个专业的{domain}专家"),

    # 第二个元组定义用户消息
    # "human"表示人类用户角色
    # {topic}是另一个变量占位符
    ("human", "请解释一下{topic}的概念和应用")
])

# 创建处理链
# 使用管道操作符"|"将提示模板和LLM连接起来
# 这表示先应用提示模板，然后将结果传递给LLM
chain = prompt | llm

# 调用链并传入变量值
# 使用invoke方法执行链，传入包含变量的字典
response = chain.invoke({
    # 替换提示模板中的{domain}变量
    "domain": "机器学习",

    # 替换提示模板中的{topic}变量
    "topic": "深度学习"
})

# 打印模型的响应内容
# response.content包含模型生成的回答
print(response.content)