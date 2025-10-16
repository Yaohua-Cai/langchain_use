from langchain_community.llms import QianfanLLMEndpoint
from langchain.chains import LLMChain, SimpleSequentialChain
from langchain.prompts import PromptTemplate

# 初始化语言模型实例
from langchain_community.llms.ollama import Ollama

# 初始化语言模型和文本分割器
llm = Ollama(
    model="deepseek-r1:1.5b",  # 指定模型名称
    temperature=0.3,  # 控制生成随机性(0-1)
    num_ctx=4096  # 上下文窗口大小
)

# 创建第一个服务链来诊断问题
diagnose_template = """你是一位技术支持专家。请帮我诊断以下问题：
问题描述: {problem_description}
支持专家: 在这种情况下，可能的问题原因是："""
diagnose_prompt_template = PromptTemplate(input_variables=["problem_description"], template=diagnose_template)
diagnose_chain = LLMChain(llm=llm, prompt=diagnose_prompt_template)

# 创建第二个服务链来提供解决方案
solution_template = """你是一位技术解决方案专家。根据诊断结果，请提供解决步骤：
诊断结果: {diagnosis}
解决方案专家: 根据上述诊断结果，以下是解决此问题的步骤："""
solution_prompt_template = PromptTemplate(input_variables=["diagnosis"], template=solution_template)
solution_chain = LLMChain(llm=llm, prompt=solution_prompt_template)

# 创建一个顺序链，将诊断链和解决方案链连接在一起
overall_chain = SimpleSequentialChain(chains=[diagnose_chain, solution_chain], verbose=True)

# 运行顺序链，输入问题描述，输出解决方案
problem_description = "我的手机无法连接网络"
solution = overall_chain.run(problem_description)
print(solution)
