# 指定文件编码为UTF-8，确保支持中文
# coding: utf-8


# 从langchain_core.prompts导入PromptTemplate和format_document
# PromptTemplate用于创建提示模板，format_document用于格式化文档
from langchain_core.prompts import PromptTemplate, format_document

# 从langchain_core.output_parsers导入StrOutputParser
# 用于将模型输出解析为字符串
from langchain_core.output_parsers import StrOutputParser

# 从langchain_community.chat_models导入ChatOllama
# 用于与Ollama聊天模型交互
from langchain_community.chat_models import ChatOllama

# 从langchain.text_splitter导入RecursiveCharacterTextSplitter
# 用于递归分割文本
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_community.document_loaders import PyPDFLoader
loader = PyPDFLoader("test.pdf")
docs = loader.load()
print(docs)


# 打印第一篇文档的元数据信息
print(docs[0].metadata)

# 创建递归字符文本分割器实例
# chunk_size=500表示每个文本块500个字符
# chunk_overlap=0表示块之间不重叠
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 0
)

# 使用分割器分割文档
chunks = text_splitter.split_documents(docs)

# 创建文档提示模板，仅包含页面内容
# {page_content}是占位符，将被实际内容替换
doc_prompt = PromptTemplate.from_template("{page_content}")

# 构建处理链(chain)，使用管道操作符(|)连接各步骤
chain = (
    # 第一步：处理输入文档
    {
        # 定义content字段的处理逻辑
        # lambda函数接收docs参数，将多个文档用双换行符连接
        "content": lambda docs: "\n\n".join(
            # 对每个文档使用format_document格式化
            format_document(doc, doc_prompt) for doc in docs
        )
    }
    # 第二步：创建总结提示模板
    | PromptTemplate.from_template(
        # 模板要求用中文总结内容，不超过50字
        "用中文总结以下内容，不需要人物介绍，字数控制在 100 字以内：\n\n{content}"
    )
    # 第三步：使用Ollama的deepseek-r1:7b模型
    | ChatOllama(model="deepseek-r1:1.5b")
    # 第四步：将输出解析为字符串
    | StrOutputParser()
)

# 调用处理链，传入前4个文本块(约2000字)
# invoke方法执行整个处理流程
tt=chain.invoke(chunks[:4])
print(tt)
