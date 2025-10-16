# 导入必要模块（严格匹配指定版本）
from langchain.chains.summarize import load_summarize_chain  # 摘要链核心功能
from langchain_community.llms import Ollama  # 本地Ollama模型接口
from langchain.docstore.document import Document  # 文档存储结构
from langchain.text_splitter import CharacterTextSplitter  # 文本分割器

# 1. 初始化本地Ollama模型（确保已运行ollama pull deepseek-r1:7b）
llm = Ollama(
    model="deepseek-r1:1.5b",  # 指定模型名称
    temperature=0.5
)

# 2. 准备示例长文本（模拟需要摘要的内容）
long_text = """
自然语言处理(NLP)是人工智能的重要分支，主要研究人与计算机之间用自然语言进行有效通信的理论和方法。
它涉及语言学、计算机科学和数学等多个学科，核心技术包括词法分析、句法分析、语义理解、机器翻译等。
近年来随着深度学习的发展，基于Transformer架构的模型如BERT、GPT等显著提升了NLP任务的性能。
"""

# 3. 创建文档对象（LangChain标准输入格式）
docs = [Document(page_content=long_text)]

# 4. 配置文本分割器（处理超长文本）
text_splitter = CharacterTextSplitter(
    chunk_size=200,  # 每个分块最大字符数
    chunk_overlap=50  # 分块间重叠字符数
)

# 5. 加载摘要链（三种模式可选）
chain = load_summarize_chain(
    llm=llm,
    # chain_type="stuff",  # 简单模式（适合短文本）
    chain_type="map_reduce",  # 分治模式（适合长文本）
    # chain_type="refine",  # 迭代优化模式（质量最高）
    verbose=True  # 显示处理过程
)


# 6. 执行摘要生成
def generate_summary(text):
    """完整摘要生成流程"""
    # 文本分块（超过chunk_size时自动分割）
    split_docs = text_splitter.create_documents([text])

    # 执行摘要链
    result = chain.run(split_docs)

    print(f"原始文本（{len(text)}字符）：\n{text[:100]}...")
    print(f"\n生成摘要（{len(result)}字符）：\n{result}\n{'=' * 50}")


# 7. 测试运行
if __name__ == "__main__":
    generate_summary(long_text)