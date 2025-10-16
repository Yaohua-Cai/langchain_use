
# 导入必要的LangChain模块
from langchain.chains import SequentialChain, LLMChain
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama

# 初始化本地Ollama模型（deepseek-r1:7b）
llm = Ollama(model="deepseek-r1:1.5b")  # 使用本地运行的Ollama服务

# 定义第一个链：生成产品名称
product_prompt = PromptTemplate(
    input_variables=["product_type"],  # 输入变量：产品类型
    template="为{product_type}设计一个创新的中文名称"  # 提示词模板
)
product_chain = LLMChain(
    llm=llm,  # 指定使用的LLM模型
    prompt=product_prompt,  # 绑定提示词模板
    output_key="product_name",  # 输出结果存储的键名
    verbose=True  # 显示详细运行日志
)

# 定义第二个链：生成广告标语
slogan_prompt = PromptTemplate(
    input_variables=["product_name"],  # 输入变量：产品名称（来自第一个链的输出）
    template="为产品'{product_name}'创作一个吸引人的中文广告标语"  # 提示词模板
)
slogan_chain = LLMChain(
    llm=llm,
    prompt=slogan_prompt,
    output_key="slogan",  # 输出结果存储的键名
    verbose=True
)

# 定义第三个链：生成产品描述
desc_prompt = PromptTemplate(
    input_variables=["product_name", "slogan"],  # 输入变量：前两个链的输出
    template="根据产品名称'{product_name}'和标语'{slogan}'，编写详细的中文产品描述"  # 提示词模板
)
desc_chain = LLMChain(
    llm=llm,
    prompt=desc_prompt,
    output_key="description",  # 输出结果存储的键名
    verbose=True
)

# 创建顺序链（Sequential Chain）
overall_chain = SequentialChain(
    chains=[product_chain, slogan_chain, desc_chain],  # 按顺序执行的链列表
    input_variables=["product_type"],  # 初始输入变量
    output_variables=["product_name", "slogan", "description"],  # 最终输出变量
    verbose=True  # 显示详细执行过程
)

# 执行顺序链
result = overall_chain({"product_type": "智能手表"})  # 传入初始参数

# 打印完整结果
print("\n最终生成结果：")
print(f"产品名称: {result['product_name']}")
print(f"广告标语: {result['slogan']}")
print(f"产品描述: {result['description']}")
