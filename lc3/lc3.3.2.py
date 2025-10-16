# 导入所需库
from langchain_community.document_loaders import UnstructuredHTMLLoader  # HTML文档加载器
from langchain.text_splitter import RecursiveCharacterTextSplitter  # 文本分割器
from langchain_community.llms import Ollama  # Ollama本地模型接口
from langchain.chains import LLMChain  # 链式调用组件
from langchain.prompts import PromptTemplate  # 提示词模板

# 初始化HTML加载器
loader = UnstructuredHTMLLoader(
    file_path="data/31.html",  # HTML文件路径（替换为实际文件）
    mode="elements",  # 解析模式：elements(按HTML元素)/single(合并为单个文档)
    post_processors=[],  # 后处理器列表（可添加自定义处理函数）
)

# 加载HTML文档
documents = loader.load()  # 返回Document对象列表，包含原始HTML元素和文本内容

# 初始化文本分割器（处理长文档）
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # 每个文本块的最大字符数
    chunk_overlap=200,  # 块之间的重叠字符数
    length_function=len,  # 计算长度的函数
    add_start_index=True,  # 是否添加起始位置索引
)

# 分割文档内容
split_docs = text_splitter.split_documents(documents)

# 初始化Ollama本地模型
llm = Ollama(
    model="deepseek-r1:1.5b",  # 指定模型名称
    temperature=0.5,  # 生成结果的确定性控制
    top_p=0.9,  # 核采样概率阈值
    num_ctx=2048,  # 上下文窗口大小
)

# 创建HTML分析提示模板
html_prompt = PromptTemplate(
    input_variables=["html_content"],
    template="""
    请分析以下HTML内容：
    {html_content}

    要求：
    1. 识别主要内容区域（如正文、导航栏等）
    2. 提取关键文本信息（去除HTML标签）
    3. 评估页面结构完整性（总分5分）
    4. 用中文输出结构化报告
    """,
)

# 创建分析处理链
analysis_chain = LLMChain(
    llm=llm,
    prompt=html_prompt,
    verbose=True,  # 显示详细执行日志
)

# 处理前3个文档块（示例）
for i, doc in enumerate(split_docs[:3]):
    print(f"\n{'=' * 30} 分析块 {i + 1} {'=' * 30}")
    result = analysis_chain.run(html_content=doc.page_content)
    print(result)

if __name__ == "__main__":
    print("HTML分析任务启动...")
