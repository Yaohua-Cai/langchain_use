
from langchain.prompts import PipelinePromptTemplate, PromptTemplate
from langchain_community.llms import Ollama

# 定义基础提示模板
base_template = """你是一个专业AI助手，请根据以下上下文回答问题：
{context}

问题：{question}
"""
base_prompt = PromptTemplate.from_template(base_template)

# 定义上下文生成模板
context_template = """请生成关于{concept}的3个关键点："""
context_prompt = PromptTemplate.from_template(context_template)

# 构建Pipeline提示
full_prompt = PipelinePromptTemplate(
    final_prompt=base_prompt,
    pipeline_prompts=[
        ("context", context_prompt),
    ],
)

# 初始化Ollama本地模型
llm = Ollama(
    model="deepseek-r1:1.5b",
    base_url="http://localhost:11434"
)

# 使用Pipeline提示
formatted_prompt = full_prompt.format(
    concept="机器学习",
    question="如何解释监督学习？"
)

# 执行模型调用
print(formatted_prompt)
response = llm(formatted_prompt)
print("生成的回答：", response)