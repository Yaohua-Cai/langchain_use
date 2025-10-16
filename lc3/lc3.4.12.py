#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma  # 改用Chroma代替FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain.chains.query_constructor.base import AttributeInfo

# 1. 文档加载与处理
loader = TextLoader("data/32.txt", encoding="utf-8")
documents = loader.load()

# 2. 中文优化文本分割
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
    separators=["\n\n", "\n", "。", "？", "！"]
)
splits = text_splitter.split_documents(documents)

# 3. 为文档添加元数据示例（实际使用时需根据文档内容自动/手动添加）
for i, doc in enumerate(splits):
    doc.metadata = {
        "source": "data/31.txt",
        "page": i // 3 + 1,  # 假设每3个片段为一页
        "category": "科技" if "AI" in doc.page_content else "其他"
    }

# 4. 使用Chroma向量数据库（支持自查询）
embeddings = OllamaEmbeddings(model="deepseek-r1:7b")
vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embeddings,
    collection_name="self-query-demo"
)

# 5. 定义元数据字段结构
metadata_field_info = [
    AttributeInfo(
        name="source",
        description="文档来源文件名",
        type="string"
    ),
    AttributeInfo(
        name="page",
        description="文档中的页码",
        type="integer"
    ),
    AttributeInfo(
        name="category",
        description="文档主题分类，如科技、历史等",
        type="string"
    )
]

# 6. 初始化本地LLM
llm = Ollama(
    model="deepseek-r1:7b",
    temperature=0.2
)

# 7. 创建自查询检索器
retriever = SelfQueryRetriever.from_llm(
    llm,
    vectorstore,
    "存储各类知识的文档库",
    metadata_field_info,
    enable_limit=True  # 启用结果数量限制
)

# 测试查询
queries = [
    "查找关于穿仓的内容",
    "内容是爆仓的内容"
]

for query in queries:
    print(f"\n查询: {query}")
    docs = retriever.get_relevant_documents(query)
    print(f"找到 {len(docs)} 条结果:")
    for i, doc in enumerate(docs):
        print(f"[{i+1}] {doc.page_content[:80]}...")
        print(f"元数据: {doc.metadata}\n")
