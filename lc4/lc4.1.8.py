from langchain.chains.router import MultiPromptChain
from langchain_community.llms import OpenAI
from langchain.chains import ConversationChain
from langchain.chains.llm import LLMChain
from langchain.prompts import PromptTemplate

# 生成技术支持相关的prompt template
tech_support_template = """你是一位非常出色的技术支持专家。你擅长解决技术相关问题。你之所以出色，是因为你能够将复杂的问题分解为各个部分，回答这些部分，然后将它们组合起来解决更广泛的问题。
这里是问题：
{input}"""

# 生成订单处理相关的prompt template
order_processing_template = """你是一位非常出色的订单处理专家。你擅长处理订单相关问题。你之所以出色，是因为你能够将复杂的问题分解为各个部分，回答这些部分，然后将它们组合起来解决更广泛的问题。

这里是问题:
{input}"""

prompt_infos = [
    {
        "name": "tech_support",
        "description": "更适合回答技术支持相关问题",
        "prompt_template": tech_support_template,
    },
    {
        "name": "order_processing",
        "description": "更适合回答订单处理相关问题",
        "prompt_template": order_processing_template,
    },
]

from langchain_community.llms.ollama import Ollama

# 初始化语言模型和文本分割器
llm = Ollama(
    model="deepseek-r1:1.5b",  # 指定模型名称
    temperature=0.3,  # 控制生成随机性(0-1)
    num_ctx=4096  # 上下文窗口大小
)

destination_chains = {}
for p_info in prompt_infos:
    name = p_info["name"]
    prompt_template = p_info["prompt_template"]
    prompt = PromptTemplate(template=prompt_template, input_variables=["input"])
    chain = LLMChain(llm=llm, prompt=prompt)
    # 把两个template 对应的chain 放到destination_chains中
    # destination_chains 就是路由的目的chain
    destination_chains[name] = chain

# 如何destination_chains 没有被选中（既不是技术支持问题也不是订单处理问题）
# 就选择default_chain 作为默认的chain
default_chain = ConversationChain(llm=llm, output_key="text", verbose=True)

from langchain.chains.router.llm_router import LLMRouterChain, RouterOutputParser
from langchain.chains.router.multi_prompt_prompt import MULTI_PROMPT_ROUTER_TEMPLATE

# 生成destination string
destinations = [f"{p['name']}: {p['description']}" for p in prompt_infos]
destinations_str = "\n".join(destinations)
print(destinations_str)

# 准备组合destination router 与输入的内容
router_template = MULTI_PROMPT_ROUTER_TEMPLATE.format(destinations=destinations_str)

# 组合destination router 与输入的内容 放入到router prompt中
router_prompt = PromptTemplate(
    template=router_template,
    input_variables=["input"],
    output_parser=RouterOutputParser(),
)

# 请求 LLM 获取合适的组合
router_chain = LLMRouterChain.from_llm(llm, router_prompt)

# 根据合适的组合生成chain
chain = MultiPromptChain(
    router_chain=router_chain,
    destination_chains=destination_chains,
    default_chain=default_chain,
    verbose=True,
)

# 执行chain
print(chain.run("如何退单?"))
print(MultiPromptChain)