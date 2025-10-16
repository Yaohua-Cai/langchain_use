# 导入LangChain所需的相关模块
# LLMChain用于创建基本的语言模型链
# RouterChain及其相关类用于实现路由功能
# PromptTemplate用于创建提示模板
# Ollama用于连接本地的Ollama模型
from langchain.chains import LLMChain, RouterChain, MultiPromptChain
from langchain.chains.router import LLMRouterChain
from langchain.chains.router.llm_router import RouterOutputParser
from langchain.chains.router.multi_prompt_prompt import MULTI_PROMPT_ROUTER_TEMPLATE
from langchain.prompts import PromptTemplate
from langchain.llms import Ollama
from langchain_core.callbacks import StreamingStdOutCallbackHandler
from langchain_openai import ChatOpenAI

# 初始化Ollama的语言模型，指定使用deepseek-r1:7b模型
# 请确保已经通过命令"ollama run deepseek-r1:7b"在本地启动了该模型
# llm = Ollama(model="deepseek-r1:7b")
llm = ChatOpenAI(
    model="glm-4.5",  # 指定使用GLM-4.5模型
    temperature=0.1,  # 控制生成随机性(0-1,越大越有创意)
    streaming=True,  # 启用流式输出模式
    callbacks=[StreamingStdOutCallbackHandler()],  # 添加标准输出回调
    openai_api_key="d90cfa3a4eb44f06a84cee2633b8e0d0.k0PZlZEbz3InOqPd",  # 替换为实际API密钥
    openai_api_base="https://open.bigmodel.cn/api/paas/v4/"  # GLM专用API端点
)

# 定义不同领域的提示模板

# 数学问题处理模板
math_template = """你是一位数学专家，擅长解决各种数学问题。
请清晰、逐步地解答以下数学问题：
{input}"""

# 历史问题处理模板
history_template = """你是一位历史学者，对各种历史事件和人物有深入了解。
请详细解答以下历史问题：
{input}"""

# 科学问题处理模板
science_template = """你是一位科学家，精通各种科学知识。
请用通俗易懂的语言解答以下科学问题：
{input}"""

# 创建提示信息列表，包含每个领域的名称、描述和对应的提示模板
prompt_infos = [
    {
        "name": "数学",
        "description": "适用于解答数学问题，包括算术、代数、几何等",
        "prompt_template": math_template
    },
    {
        "name": "历史",
        "description": "适用于解答历史事件、人物、时间线等相关问题",
        "prompt_template": history_template
    },
    {
        "name": "科学",
        "description": "适用于解答物理、化学、生物等自然科学相关问题",
        "prompt_template": science_template
    }
]

# 创建目标链字典，将每个领域名称映射到对应的处理链
destination_chains = {}
# 遍历提示信息列表
for p_info in prompt_infos:
    # 为每个领域创建提示模板
    prompt = PromptTemplate(
        template=p_info["prompt_template"],  # 使用定义好的模板
        input_variables=["input"]  # 输入变量为"input"
    )
    # 创建该领域的LLM处理链
    chain = LLMChain(llm=llm, prompt=prompt)
    # 将链添加到目标链字典，键为领域名称
    print(p_info["name"])
    destination_chains[p_info["name"]] = chain

# 提取所有目标链的名称和描述，用于路由提示
destinations = [f"{p['name']}: {p['description']}" for p in prompt_infos]
print(destinations)
# 格式化路由模板，加入所有可用的目标链信息
router_template = MULTI_PROMPT_ROUTER_TEMPLATE.format(
    destinations="\n".join(destinations)
)

# 创建路由提示模板
router_prompt = PromptTemplate(
    template=router_template,  # 使用格式化后的路由模板
    input_variables=["input"],  # 输入变量为"input"
    output_parser=RouterOutputParser()  # 指定输出解析器，用于解析路由结果
)

# 创建路由链，负责决定将输入路由到哪个目标链
router_chain = LLMRouterChain.from_llm(
    llm,  # 使用的语言模型
    router_prompt  # 路由提示模板
)

# 创建默认链，当无法确定应该路由到哪个特定链时使用
default_prompt = PromptTemplate(
    template="请解答以下问题：{input}",
    input_variables=["input"]
)
default_chain = LLMChain(llm=llm, prompt=default_prompt)

# 创建多提示链（即Router Chain），将路由链、目标链和默认链组合起来
router_chain = MultiPromptChain(
    router_chain=router_chain,  # 路由链
    destination_chains=destination_chains,  # 目标链字典
    default_chain=default_chain,  # 默认链
    verbose=True  # 启用详细输出，便于观察路由过程
)

# 测试Router Chain功能

print("===== 测试1：数学问题 =====")
# 这个问题应该被路由到"数学"链
print(router_chain.run("请计算：3的平方加上5的立方等于多少？"))

print("\n===== 测试2：历史问题 =====")
# 这个问题应该被路由到"历史"链
print(router_chain.run("第二次世界大战全面爆发的标志是什么事件？"))

print("\n===== 测试3：科学问题 =====")
# 这个问题应该被路由到"科学"链
print(router_chain.run("为什么月亮会有不同的月相变化？"))

print("\n===== 测试4：通用问题 =====")
# 这个问题应该由默认链处理
print(router_chain.run("你能介绍一下你自己的功能吗？"))