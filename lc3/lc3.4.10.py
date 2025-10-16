
# -*- coding: utf-8 -*-
import os
from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.storage import InMemoryStore
from langchain.retrievers import ParentDocumentRetriever

# 初始化Ollama本地模型 - 使用deepseek-r1:7b模型
llm = Ollama(model="deepseek-r1:7b", temperature=0.1)
# 初始化Ollama的嵌入模型 - 用于生成文本向量
embeddings = OllamaEmbeddings(model="deepseek-r1:7b")

# 加载文档 - 从指定目录加载所有txt文件
loader = DirectoryLoader('./data2/', glob="**/*.txt")
documents = loader.load()

# 创建父文档分割器 - 大块分割用于保留上下文
parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,  # 父文档块大小
    chunk_overlap=200,  # 块间重叠
    separators=["\n\n", "\n", " ", ""]  # 分割符优先级
)

# 创建子文档分割器 - 小块分割用于检索
child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,  # 子文档块大小
    chunk_overlap=50,  # 块间重叠
    separators=["\n\n", "\n", " ", ""]  # 分割符优先级
)

# 创建向量存储 - 用于存储子文档的嵌入向量
vectorstore = FAISS.from_documents(
    [documents[0]],  # 初始文档(空文档)
    embeddings,  # 嵌入模型
    distance_strategy="COSINE"  # 相似度计算方式
)

# 创建内存存储 - 用于存储父文档
store = InMemoryStore()

# 创建父文档检索器
retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,  # 向量数据库
    docstore=store,  # 文档存储
    child_splitter=child_splitter,  # 子文档分割器
    parent_splitter=parent_splitter,  # 父文档分割器
    search_kwargs={"k": 3}  # 返回最相似的3个子文档
)

# 添加文档到检索器
retriever.add_documents(documents)

# 创建问答链
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,  # 语言模型
    chain_type="stuff",  # 处理方式
    retriever=retriever,  # 检索器
    return_source_documents=True  # 返回源文档
)

# 示例查询
query = "什么是神经网络？"
result = qa_chain({"query": query})

# 打印结果
print("问题:", query)
print("答案:", result["result"])
print("参考文档:")
for doc in result["source_documents"]:
    print("-" * 50)
    print("文档片段:", doc.page_content[:200] + "...")
    print("元数据:", doc.metadata)
