# !/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import logging
import numpy as np
from typing import List, Dict

# LangChain核心组件
from langchain.document_loaders import TextLoader  # 文本加载器
from langchain.text_splitter import RecursiveCharacterTextSplitter  # 递归文本分割器
from langchain.embeddings import OllamaEmbeddings  # 本地嵌入模型
from langchain.vectorstores import FAISS  # 向量数据库
from langchain.schema import Document  # 文档结构定义


class LocalEmbeddingSystem:
    def __init__(self, model_name: str = "deepseek-r1:7b"):
        """
        初始化嵌入系统
        :param model_name: 本地Ollama模型名称
        """
        # 配置日志系统
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

        # 初始化嵌入模型（核心组件）
        self.embeddings = OllamaEmbeddings(
            model=model_name,
            num_ctx=2048,  # 上下文窗口大小
            embed_instruction="为以下文本生成嵌入向量：",  # 嵌入指令前缀
            query_instruction="搜索与以下内容相关的文档："  # 查询指令前缀
        )

    def load_and_chunk_documents(self, file_path: str) -> List[Document]:
        """
        加载并分块处理文档
        :param file_path: 文本文件路径
        :return: 分块后的文档列表
        """
        try:
            # 1. 加载原始文本文件（自动处理编码）
            loader = TextLoader(file_path, encoding='utf-8')
            raw_documents = loader.load()

            # 2. 中文优化文本分块（保留语义上下文）
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,  # 每个块1000字符
                chunk_overlap=200,  # 块间重叠200字符
                separators=["\n\n", "\n", "。", "！", "？"]  # 中文分句符
            )
            return text_splitter.split_documents(raw_documents)

        except Exception as e:
            self.logger.error(f"文档处理失败: {str(e)}")
            raise

    def generate_embeddings(self, documents: List[Document]) -> List[List[float]]:
        """
        为文档列表生成嵌入向量
        :param documents: 文档对象列表
        :return: 嵌入向量列表
        """
        try:
            # 提取纯文本内容
            texts = [doc.page_content for doc in documents]

            # 批量生成嵌入向量（优化性能）
            embeddings = self.embeddings.embed_documents(texts)

            self.logger.info(f"成功生成 {len(embeddings)} 个嵌入向量")
            return embeddings

        except Exception as e:
            self.logger.error(f"嵌入生成失败: {str(e)}")
            raise

    def build_vector_store(self, documents: List[Document], persist_dir: str = "vector_db"):
        """
        构建向量存储并持久化
        :param documents: 文档列表
        :param persist_dir: 存储目录
        """
        try:
            # 创建FAISS向量存储（支持相似度搜索）
            self.vectorstore = FAISS.from_documents(
                documents,
                self.embeddings
            )

            # 持久化到本地
            os.makedirs(persist_dir, exist_ok=True)
            self.vectorstore.save_local(persist_dir)
            self.logger.info(f"向量存储已保存至 {persist_dir}")

        except Exception as e:
            self.logger.error(f"向量存储构建失败: {str(e)}")
            raise

    def query_embeddings(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        查询相似嵌入
        :param query: 查询文本
        :param top_k: 返回最相似结果数量
        :return: 相似结果列表（包含内容和相似度）
        """
        if not hasattr(self, 'vectorstore'):
            raise ValueError("请先构建向量存储")

        try:
            # 获取查询文本的嵌入向量
            query_embedding = self.embeddings.embed_query(query)

            # 在向量库中搜索相似内容
            docs_and_scores = self.vectorstore.similarity_search_with_score_by_vector(
                query_embedding,
                k=top_k  # 返回top_k个结果
            )

            # 格式化结果
            results = []
            for doc, score in docs_and_scores:
                results.append({
                    "content": doc.page_content,
                    "score": float(score),  # 转换为Python原生float
                    "source": doc.metadata.get("source", "unknown")
                })

            return results

        except Exception as e:
            self.logger.error(f"查询失败: {str(e)}")
            raise


if __name__ == "__main__":
    # 使用示例
    embed_system = LocalEmbeddingSystem()

    # 1. 加载并处理文档
    docs = embed_system.load_and_chunk_documents("data/32.txt")  # 替换为你的文件

    # 2. 生成嵌入向量（可选查看）
    embeddings = embed_system.generate_embeddings(docs)
    print(f"示例向量维度: {len(embeddings[0])}")  # 显示向量维度

    # 3. 构建向量存储
    embed_system.build_vector_store(docs, "my_vector_db")

    # 4. 执行查询
    while True:
        query = input("\n请输入查询内容(输入q退出): ")
        if query.lower() == 'q':
            break

        results = embed_system.query_embeddings(query)

        print("\n相似结果：")
        for i, res in enumerate(results, 1):
            print(f"\n#{i} [相似度: {res['score']:.4f}]")
            print(f"来源: {res['source']}")
            print("-" * 50)
            print(res["content"][:200] + "...")  # 显示前200字符
            print("-" * 50)
