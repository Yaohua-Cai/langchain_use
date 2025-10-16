# 导入functools模块的partial函数，用于创建部分应用函数
from functools import partial

# 导入LangChain相关组件
from langchain_community.chat_models import ChatOllama  # Ollama本地模型接口
from langchain_core.prompts import PromptTemplate, format_document  # 提示词模板工具
from langchain_core.output_parsers import StrOutputParser  # 字符串输出解析器
from langchain.text_splitter import RecursiveCharacterTextSplitter  # 递归文本分割器

# PDF文档加载模块
from langchain_community.document_loaders import PyPDFLoader
# 创建PDF加载器实例，指定要加载的PDF文件路径
loader = PyPDFLoader("test.pdf")
# 执行文档加载操作，返回Document对象列表
docs = loader.load()
# 打印加载的文档内容（调试用）
print(docs)

# 创建递归文本分割器实例
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,  # 每个文本块的最大字符数
    chunk_overlap=50  # 块之间的重叠字符数（避免语义断裂）
)
# 对文档进行分块处理
chunks = text_splitter.split_documents(docs)

# 初始化Ollama本地语言模型
llm = ChatOllama(model="deepseek-r1:1.5b")  # 指定7B参数的deepseek模型

# 创建文档格式化工具
document_prompt = PromptTemplate.from_template("{page_content}")  # 简单模板只提取内容
# 使用partial预先绑定prompt参数，创建专用格式化函数
partial_format_document = partial(format_document, prompt=document_prompt)

# 构建Map处理链（分治阶段）
map_chain = (
    # 输入上下文格式化为文档内容
    {"context": partial_format_document}
    # 组合成总结提示词模板
    | PromptTemplate.from_template("Summarize this content:\n\n{context}")
    # 传递给语言模型处理
    | llm
    # 解析模型输出为字符串
    | StrOutputParser()
)

# 构建Reduce处理链（聚合阶段）
reduce_chain = (
    # 将多个字符串用双换行符连接
    {"context": lambda strs: "\n\n".join(strs)}
    # 组合成合并提示词模板
    | PromptTemplate.from_template("Combine these summaries:\n\n{context}")
    # 传递给语言模型处理
    | llm
    # 解析最终输出为字符串
    | StrOutputParser()
)

# 组合MapReduce流程
map_reduce = (
    map_chain.map()  # 对每个文档并行执行map操作
    | reduce_chain  # 聚合所有map结果
)
# 执行处理流程（限制并发数为5）
xyaz = map_reduce.invoke(
    chunks[:4],  # 只处理前4个文本块（演示用）
    config={"max_concurrency": 5}  # 最大并发控制
)
# 打印最终汇总结果
print(xyaz)
