# 导入functools模块的partial函数，用于创建部分应用函数
from functools import partial
# 导入operator模块的itemgetter，用于字典键值提取
from operator import itemgetter

# 导入LangChain相关组件
from langchain_community.chat_models import ChatOllama  # Ollama本地模型接口
from langchain_core.prompts import PromptTemplate, format_document  # 提示词模板工具
from langchain_core.output_parsers import StrOutputParser  # 字符串输出解析器
from langchain_community.document_loaders import ArxivLoader  # Arxiv论文加载器（未使用）
from langchain.text_splitter import RecursiveCharacterTextSplitter  # 递归文本分割器

# PDF文档加载模块
from langchain_community.document_loaders import PyPDFLoader
# 创建PDF加载器实例，指定要加载的PDF文件路径
loader = PyPDFLoader("test.pdf")
# 执行文档加载操作，返回Document对象列表（包含页面内容和元数据）
docs = loader.load()
# 打印加载的文档内容（调试用）
print(docs)

# 创建递归文本分割器实例
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,  # 每个文本块的最大字符数
    chunk_overlap=50  # 块之间的重叠字符数（保持上下文连贯性）
)
# 对文档进行分块处理，返回分块后的Document列表
chunks = text_splitter.split_documents(docs)

# 初始化Ollama本地语言模型（使用7B参数的deepseek模型）
llm = ChatOllama(model="deepseek-r1:7b")

# 创建文档内容提取模板（仅提取page_content字段）
document_prompt = PromptTemplate.from_template("{page_content}")
# 创建专用格式化函数（预先绑定prompt参数）
partial_format_document = partial(format_document, prompt=document_prompt)

# 构建初始总结链（处理第一个文档）
first_prompt = PromptTemplate.from_template("内容总结:\n\n{context}")
# 打印提示词模板结构（调试用）
print(first_prompt)
# 构建处理流水线：格式化文档 -> 应用提示词 -> 模型处理 -> 输出解析
context_chain = (
    {"context": partial_format_document}  # 输入处理
    | first_prompt  # 模板应用
    | llm  # 模型推理
    | StrOutputParser()  # 输出标准化
)
# 打印链结构（调试用）
print(context_chain)

# 构建迭代优化链（refine模式）
refine_prompt = PromptTemplate.from_template(
    "这是你第一次总结: {prev_response}. "  # 保留之前总结
    "基于上下文进行增加: {context}"  # 新增内容
)
# 构建refine处理流水线
refine_chain = (
    {
        "prev_response": itemgetter("prev_response"),  # 提取前次结果
        "context": lambda x: partial_format_document(x["doc"])  # 格式化新文档
    }
    | refine_prompt  # 应用优化模板
    | llm  # 模型推理
    | StrOutputParser()  # 输出标准化
)

# 定义迭代优化函数
def refine_loop(docs):
    """文档总结迭代优化流程"""
    # 第一步：生成初始总结
    summary = context_chain.invoke(docs[0])
    # 后续文档迭代优化
    for i, doc in enumerate(docs[1:]):
        summary = refine_chain.invoke({
            "prev_response": summary,  # 传入当前总结
            "doc": doc  # 传入新文档
        })
    return summary

# 执行迭代总结流程（仅处理前4个分块作为示例）
summary = refine_loop(chunks[:4])
# 打印最终优化后的总结
print(summary)
