# 导入所需库
from langchain.document_loaders import UnstructuredMarkdownLoader  # Markdown文档加载器
from langchain.text_splitter import MarkdownHeaderTextSplitter  # Markdown专用文本分割器
from langchain.chains import LLMChain  # 链式调用组件
from langchain.prompts import PromptTemplate  # 提示词模板
from langchain_community.chat_models import ChatOpenAI
from langchain_core.callbacks import StreamingStdOutCallbackHandler


def load_markdown(file_path: str):
    """加载并预处理Markdown文档"""
    # 初始化Markdown加载器
    loader = UnstructuredMarkdownLoader(
        file_path=file_path,
        mode="elements",  # 解析模式：elements(按元素)/single(合并文档)
        post_processors=[],  # 可添加自定义后处理器
    )

    # 加载文档（返回Document对象列表）
    documents = loader.load()
    return documents


def split_by_headers(docs):
    """按标题层级分割Markdown文档"""
    # 配置标题分割规则（h1-h3）
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3")
    ]

    # 初始化Markdown分割器
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        return_each_line=False  # 是否逐行返回
    )

    # 执行分割（保留标题层级关系）
    split_docs = []
    for doc in docs:
        split_docs.extend(markdown_splitter.split_text(doc.page_content))
    return split_docs


def init_llm_chain():
    """初始化本地模型分析链"""
    # 配置Ollama本地模型
    llm = ChatOpenAI(
    model="glm-4.5",
    temperature=0.7,  # 保持适度创造性
    streaming=True,
    callbacks=[StreamingStdOutCallbackHandler()],
    openai_api_key="d90cfa3a4eb44f06a84cee2633b8e0d0.k0PZlZEbz3InOqPd",  # 替换为有效API密钥
    openai_api_base="https://open.bigmodel.cn/api/paas/v4/"
)

    # 创建Markdown分析提示模板
    prompt = PromptTemplate(
        input_variables=["content"],
        template="""
        请分析以下Markdown内容：
        {content}

        要求：
        1. 识别文档结构（标题层级关系）
        2. 提取代码块和技术术语（标注语言类型）
        3. 评估文档完整性（总分5分）
        4. 用中文输出结构化报告
        """
    )

    # 构建分析处理链
    return LLMChain(llm=llm, prompt=prompt, verbose=True)


def analyze_sections(chain, docs):
    """执行文档内容分析"""
    for i, doc in enumerate(docs[:3]):  # 示例分析前3段
        print(f"\n{'=' * 30} 分析段 {i + 1} {'=' * 30}")
        print(chain.run(content=doc.page_content))


if __name__ == "__main__":
    # 示例文件路径（替换为实际文件）
    md_file = "data/31.md"

    # 执行处理流程
    raw_docs = load_markdown(md_file)
    structured_docs = split_by_headers(raw_docs)
    analysis_chain = init_llm_chain()
    analyze_sections(analysis_chain, structured_docs)
