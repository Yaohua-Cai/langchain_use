
# 导入LangChain工具装饰器
from langchain.tools import tool

# 导入LangChain代理相关组件
from langchain.agents import AgentExecutor, create_react_agent
from langchain import hub  # LangChain的提示词中心
from langchain_openai import ChatOpenAI  # OpenAI聊天模型封装

# 定义天气查询工具函数
@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气信息"""
    # 这里应该调用真实的天气API
    # 示例返回固定值
    return f"{city}的天气：晴天，温度25°C，湿度60%"

# 定义股票查询工具函数
@tool
def get_stock_price(symbol):
    """获取股票价格"""
    # 模拟股票API调用
    return {
        "symbol": symbol,
        "price": 150.25,
        "change": "+2.5%"
    }

# 创建LLM实例(实际使用智谱AI的GLM-4模型)
llm = ChatOpenAI(
    model="glm-4-plus",  # 指定模型
    openai_api_key="d90cfa3a4eb44f06a84cee2633b8e0d0.k0PZlZEbz3InOqPd",  # API密钥(示例)
    openai_api_base="https://open.bigmodel.cn/api/paas/v4/",  # 自定义API地址
)

# 将工具函数放入列表
tools = [get_weather, get_stock_price]

# 创建代理
prompt = hub.pull("hwchase17/react")  # 从提示词中心获取预设提示模板
print(prompt)
agent = create_react_agent(llm, tools, prompt)  # 创建React风格的代理
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,  # 开启详细日志
    max_iterations=3  # 最大迭代次数
)

# 使用代理执行任务
result = agent_executor.invoke({
    # "input": "上海今天天气怎么样？然后帮我查询股票000001价格？最后帮我查一下上海徐家汇的经纬度"
    "input": "先帮我查询股市000002？然后查询上海今天天气怎么样？最后帮我查一下上海徐家汇的经纬度"
})
print(result['output'])  # 打印代理执行结果