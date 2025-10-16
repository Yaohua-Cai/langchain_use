# !/usr/bin/env python3
# -*- coding: utf-8 -*-

from langchain.document_transformers import (
    Html2TextTransformer,  # HTML转纯文本转换器
    EmbeddingsRedundantFilter,  # 基于嵌入的重复内容过滤器
    LongContextReorder,  # 长文本上下文重排序器
    DoctranPropertyExtractor  # 结构化属性提取器
)
from langchain.document_loaders import UnstructuredHTMLLoader  # 本地HTML加载器
from langchain.text_splitter import RecursiveCharacterTextSplitter  # 递归分块器
from langchain.embeddings import OllamaEmbeddings  # 本地嵌入模型
from langchain.llms import Ollama  # 本地LLM接口
from typing import List
import hashlib
import os

from langchain_core.documents import Document


class AdvancedDocumentTransformer:
    def __init__(self, html_path: str):
        """
        初始化文档处理流水线
        :param html_path: 本地HTML文件路径
        """
        # 验证文件存在性
        if not os.path.exists(html_path):
            raise FileNotFoundError(f"HTML文件不存在: {html_path}")

        self.html_path = html_path
        self.llm = Ollama(model="deepseek-r1:1.5b")  # 本地7B模型
        self.embeddings = OllamaEmbeddings(model="deepseek-r1:1.5b")  # 嵌入模型

        # 初始化文档转换器链
        self.transformers = [
            self._init_html_cleaner(),  # HTML净化
            self._init_chunk_splitter(),  # 智能分块
            self._init_metadata_extractor(),  # 元数据提取
            self._init_duplicate_filter(),  # 重复过滤
            self._init_context_reorder()  # 上下文重组
        ]

    def _init_html_cleaner(self):
        """初始化HTML净化转换器"""
        return Html2TextTransformer()  # 移除HTML标签保留正文

    def _init_chunk_splitter(self):
        """初始化中文优化分块器"""
        return RecursiveCharacterTextSplitter(
            chunk_size=1500,  # 每个块1500字符
            chunk_overlap=200,  # 块间重叠200字符
            separators=["\n\n", "\n", "。", "！", "？"]  # 中文分句符
        )

    def _init_metadata_extractor(self):
        """自定义元数据提取器"""

        class MetadataEnhancer:
            def transform_documents(self, docs: List[Document]) -> List[Document]:
                for doc in docs:
                    # 添加内容指纹
                    doc.metadata["fingerprint"] = hashlib.sha256(
                        doc.page_content.encode()
                    ).hexdigest()
                    # 添加处理标记
                    doc.metadata["processor"] = "deepseek-r1:1.5b"
                return docs

        return MetadataEnhancer()

    def _init_duplicate_filter(self):
        """初始化重复内容过滤器"""
        return EmbeddingsRedundantFilter(
            embeddings=self.embeddings,  # 必须传入嵌入模型
            similarity_threshold=0.85  # 相似度阈值
        )

    def _init_context_reorder(self):
        """初始化上下文重排序器"""
        return LongContextReorder()  # 优化长文档阅读顺序

    def process_document(self) -> List[Document]:
        """执行完整文档处理流水线"""
        # 1. 加载原始HTML
        loader = UnstructuredHTMLLoader(self.html_path)
        raw_docs = loader.load()

        # 2. 依次应用转换器
        processed_docs = raw_docs
        for transformer in self.transformers:
            processed_docs = transformer.transform_documents(processed_docs)

        return processed_docs


if __name__ == "__main__":
    # 使用示例
    processor = AdvancedDocumentTransformer("data/31.html")  # 替换为实际路径
    result = processor.process_document()

    # 输出处理结果
    print(f"生成{len(result)}个文档块")
    for i, doc in enumerate(result[:3]):  # 打印前3个结果
        print(f"\n=== 文档块 {i + 1} ===")
        print(f"元数据: {doc.metadata}")
        print(f"内容预览: {doc.page_content[:200]}...")
