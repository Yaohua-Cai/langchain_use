# 导入所需库
import os  # 操作系统接口
from langchain.document_loaders import PyPDFLoader  # PDF文档加载器
from langchain.text_splitter import RecursiveCharacterTextSplitter  # 递归文本分割器
from langchain.llms import Ollama  # Ollama本地模型接口
from langchain.chains import LLMChain  # 链式调用组件
from langchain.prompts import PromptTemplate  # 提示词模板
from langchain_core.callbacks import StreamingStdOutCallbackHandler
from langchain_openai import ChatOpenAI
import os


def load_pdf(file_path: str):
    """
    加载PDF文档并预处理
    :param file_path: PDF文件路径
    :return: 分割后的文档片段
    """
    # 初始化PDF加载器（自动检测页码）
    loader = PyPDFLoader(
        file_path=file_path,
        extract_images=False,  # 不提取图片内容
        headers=None  # 可配置HTTP请求头（网络PDF时使用）
    )

    # 加载文档（返回每页的Document对象列表）
    pages = loader.load()

    # 配置递归文本分割器（保持语义完整性）
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,  # 每个片段最大字符数
        chunk_overlap=200,  # 片段间重叠字符数
        length_function=len,  # 长度计算函数
        add_start_index=True  # 保留原始位置索引
    )

    # 执行文档分割（处理长文本）
    return text_splitter.split_documents(pages)


def init_analysis_chain():
    """
    初始化PDF分析链
    :return: 配置好的LLMChain对象
    """
    # 创建Ollama本地模型实例
    llm = ChatOpenAI(
    model="glm-4.5",
    temperature=0.7,  # 保持适度创造性
    streaming=True,
    callbacks=[StreamingStdOutCallbackHandler()],
    openai_api_key=os.environ.get("Zhipu_API_KEY"),  # 替换为有效API密钥
    openai_api_base="https://open.bigmodel.cn/api/paas/v4/"
)


    # 设计PDF分析提示模板
    prompt_template = """
    请分析以下PDF文档内容：
    {text}

    请完成以下任务：
    1. 识别文档类型（技术报告/学术论文/商业文件等）
    2. 提取核心论点或关键数据
    3. 标注文档结构特征（章节/图表/参考文献等）
    4. 评估内容质量（1-5分）
    5. 用中文输出结构化报告

    注意：保持专业客观的分析视角"""

    # 构建提示词模板
    prompt = PromptTemplate(
        input_variables=["text"],
        template=prompt_template,
        validate_template=True  # 启用模板验证
    )

    # 创建分析处理链
    return LLMChain(
        llm=llm,
        prompt=prompt,
        verbose=True  # 显示详细执行日志
    )


def analyze_pdf(chain, documents):
    """
    执行PDF内容分析
    :param chain: 配置好的分析链
    :param documents: 分割后的文档片段
    """
    for i, doc in enumerate(documents[:5]):  # 示例分析前5个片段
        print(f"\n{'=' * 40} 分析片段 {i + 1} {'=' * 40}")
        print(chain.run(text=doc.page_content))
        print(f"\n元数据：{doc.metadata}")  # 打印页码等元信息


if __name__ == "__main__":
    # 示例PDF路径（替换为实际文件）
    pdf_file = "data/test.pdf"

    # 检查文件是否存在
    if not os.path.exists(pdf_file):
        raise FileNotFoundError(f"PDF文件不存在：{pdf_file}")

    # 执行处理流程
    split_docs = load_pdf(pdf_file)
    analysis_chain = init_analysis_chain()
    analyze_pdf(analysis_chain, split_docs)
