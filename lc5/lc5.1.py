
from langchain_community.llms import Ollama  # 导入Ollama本地模型接口
from langchain.agents import AgentExecutor, create_react_agent  # 导入ReAct相关组件
from langchain import hub  # 导入提示词仓库
from langchain.tools import Tool  # 导入工具基类
from langchain_core.prompts import ChatPromptTemplate  # 导入提示词模板

# 初始化本地Ollama模型 (使用deepseek-r1:7b模型)
llm = Ollama(
    model="deepseek-r1:1.5b",  # 指定模型名称
    temperature=0.5 # 控制生成随机性
)

# 自定义工具1：计算器功能
def calculate(expression: str) -> str:
    """执行数学计算"""
    try:
        result = eval(expression)  # 安全提示：实际生产环境应使用更安全的计算方式
        return f"计算结果: {result}"
    except:
        return "计算失败，请检查表达式格式"

# 自定义工具2：文本长度统计
def text_length(text: str) -> str:
    """统计文本长度"""
    return f"文本长度为: {len(text)} 字符"

# 创建工具列表 (ReAct的核心组件)
tools = [
    Tool(
        name="Calculator",  # 工具名称
        func=calculate,  # 工具函数
        description="用于数学表达式计算，输入必须是有效数学表达式"  # 工具描述
    ),
    Tool(
        name="TextLength",
        func=text_length,
        description="用于统计输入文本的字符长度"
    )
]

# 从LangChain Hub获取ReAct标准提示词
prompt = hub.pull("hwchase17/react")  # 官方ReAct提示模板
print(prompt)
# 创建ReAct代理
agent = create_react_agent(
    llm=llm,  # 使用的语言模型
    tools=tools,  # 可用工具集
    prompt=prompt  # 提示词模板
)
print(100)
print(agent.get_prompts())

# 创建代理执行器
agent_executor = AgentExecutor(
    agent=agent,  # ReAct代理
    tools=tools,  # 工具集
    verbose=True,  # 显示详细执行过程
    handle_parsing_errors=True  # 自动处理解析错误
)

def run_agent(query):
    """执行代理并处理结果"""
    try:
        result = agent_executor.invoke({"input": query})
        return result["output"]
    except Exception as e:
        return f"执行出错: {str(e)}"

if __name__ == "__main__":
    print("ReAct代理系统已启动(输入'退出'结束)")
    while True:
        user_input = input("\n你的问题: ")
        if user_input.lower() in ["退出", "exit"]:
            break
        response = run_agent(user_input)
        print(f"\nAI回复: {response}")
    print("系统已关闭")
