# !/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import logging
from typing import List, Dict

# LangChain核心组件
from langchain.document_loaders import TextLoader  # 文本加载器
from langchain.text_splitter import RecursiveCharacterTextSplitter  # 递归文本分割器
from langchain.embeddings import OllamaEmbeddings  # 本地嵌入模型
from langchain.vectorstores import FAISS  # 向量数据库
from langchain.llms import Ollama  # 本地LLM接口
from langchain.retrievers import ContextualCompressionRetriever  # 上下文压缩检索器
from langchain.retrievers.document_compressors import LLMChainExtractor  # LLM内容提取器
from langchain_core.documents import Document


class ContextCompressionRetrieverSystem:
    def __init__(self, model_name: str = "deepseek-r1:7b"):
        """
        初始化上下文压缩检索系统
        :param model_name: 本地Ollama模型名称
        """
        # 配置日志系统
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

        # 初始化嵌入模型（用于向量化存储）
        self.embeddings = OllamaEmbeddings(
            model=model_name,
            num_ctx=2048  # 上下文窗口大小
        )

        # 初始化大语言模型（用于内容压缩）
        self.llm = Ollama(
            model=model_name,
            temperature=0.3,  # 较低温度保证内容准确性
            num_ctx=4096
        )

    def load_and_process_documents(self, file_path: str) -> List[Document]:
        """
        加载并处理文档
        :param file_path: 文本文件路径
        :return: 处理后的文档列表
        """
        try:
            # 1. 加载原始文本文件
            loader = TextLoader(file_path, encoding='utf-8')
            documents = loader.load()

            # 2. 中文优化文本分块
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1500,  # 较大块以保留完整上下文
                chunk_overlap=300,  # 较大重叠保证边界连续性
                separators=["\n\n", "\n", "。", "！", "？"]  # 中文分句符
            )
            return text_splitter.split_documents(documents)

        except Exception as e:
            self.logger.error(f"文档处理失败: {str(e)}")
            raise

    def build_retriever(self, documents: List[Document], persist_dir: str = None):
        """
        构建上下文压缩检索器
        :param documents: 文档列表
        :param persist_dir: 向量存储持久化目录
        """
        try:
            # 1. 创建基础向量存储
            vectorstore = FAISS.from_documents(
                documents,
                self.embeddings
            )

            # 2. 持久化向量存储（可选）
            if persist_dir:
                os.makedirs(persist_dir, exist_ok=True)
                vectorstore.save_local(persist_dir)
                self.logger.info(f"向量存储已保存至 {persist_dir}")

            # 3. 创建基础检索器
            base_retriever = vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 10}  # 检索较多原始结果供压缩
            )

            # 4. 创建LLM内容提取器（核心压缩组件）
            compressor = LLMChainExtractor.from_llm(self.llm)

            # 5. 构建上下文压缩检索器
            self.compression_retriever = ContextualCompressionRetriever(
                base_compressor=compressor,
                base_retriever=base_retriever,
                verbose=True  # 显示压缩过程
            )

            self.logger.info("上下文压缩检索器构建完成")

        except Exception as e:
            self.logger.error(f"检索器构建失败: {str(e)}")
            raise

    def retrieve_compressed_docs(self, query: str) -> List[Dict]:
        """
        执行上下文压缩检索
        :param query: 查询文本
        :return: 压缩后的文档信息列表
        """
        if not hasattr(self, 'compression_retriever'):
            raise ValueError("请先构建检索器")

        try:
            # 执行压缩检索
            compressed_docs = self.compression_retriever.get_relevant_documents(query)

            # 格式化结果
            results = []
            for doc in compressed_docs:
                results.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "length": len(doc.page_content)  # 记录压缩后长度
                })

            return results

        except Exception as e:
            self.logger.error(f"检索失败: {str(e)}")
            raise


if __name__ == "__main__":
    # 使用示例
    system = ContextCompressionRetrieverSystem()

    # 1. 加载并处理文档
    docs = system.load_and_process_documents("data/32.txt")  # 替换为你的文件

    # 2. 构建压缩检索器
    system.build_retriever(docs, "compressed_vector_db")

    # 3. 交互式查询
    print("上下文压缩检索系统已就绪（输入q退出）")
    while True:
        query = input("\n请输入查询内容：")
        if query.lower() == 'q':
            break

        try:
            results = system.retrieve_compressed_docs(query)

            print(f"\n找到 {len(results)} 个相关片段：")
            for i, res in enumerate(results, 1):
                print(f"\n#{i} [长度: {res['length']}字符]")
                print(f"来源: {res['metadata'].get('source', '未知')}")
                print("-" * 60)
                print(res["content"])
                print("-" * 60)

        except Exception as e:
            print(f"处理出错: {str(e)}")
