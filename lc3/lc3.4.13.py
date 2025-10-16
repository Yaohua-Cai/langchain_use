# !/usr/bin/env python3
# -*- coding: utf-8 -*-

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.document_transformers import LongContextReorder
from langchain.chains import RetrievalQA
from langchain_core.retrievers import BaseRetriever
from typing import List
from langchain_core.documents import Document


# 修正版检索器（解决vectorstore字段缺失问题）
class FixedReorderingRetriever(BaseRetriever):
    def __init__(self, base_retriever, reordering):
        super().__init__()
        self._base_retriever = base_retriever  # 存储基础检索器
        self._reordering = reordering  # 存储重排序器

    def _get_relevant_documents(self, query: str, **kwargs) -> List[Document]:
        # 先获取原始结果
        docs = self._base_retriever.get_relevant_documents(query, **kwargs)
        # 应用重排序
        return self._reordering.transform_documents(docs)


# 文档处理流程
def process_documents(file_path):
    loader = TextLoader(file_path, encoding="utf-8")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,  # 增大块大小适应长文本
        chunk_overlap=150,
        separators=["\n\n", "\n", "。", "？", "！"]
    )
    return text_splitter.split_documents(loader.load())


# 初始化问答系统
def init_qa_system():
    # 1. 处理文档
    splits = process_documents("data/55.txt")

    # 2. 创建向量库
    embeddings = OllamaEmbeddings(model="deepseek-r1:7b")
    vectorstore = FAISS.from_documents(splits, embeddings)

    # 3. 创建重排序组件
    reordering = LongContextReorder()

    # 4. 构建修正版检索器
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 15})
    custom_retriever = FixedReorderingRetriever(base_retriever, reordering)

    # 5. 初始化LLM
    llm = Ollama(model="deepseek-r1:7b", temperature=0.2)

    # 6. 创建问答链
    return RetrievalQA.from_chain_type(
        llm,
        retriever=custom_retriever,
        chain_type="stuff"
    )


# 主函数
if __name__ == "__main__":
    qa_system = init_qa_system()
    while True:
        query = input("\n请输入问题(q退出): ")
        if query.lower() == 'q':
            break
        result = qa_system.invoke({"query": query})
        print(f"\n回答: {result['result']}")
