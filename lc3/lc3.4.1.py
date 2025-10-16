from langchain.document_loaders import TextLoader  # 基础文本加载器
from langchain.text_splitter import RecursiveCharacterTextSplitter  # 递归文本分割器
from langchain.schema import Document  # LangChain文档标准格式
from langchain.llms import Ollama  # Ollama本地模型接口
from typing import List  # 类型提示支持
import hashlib  # 生成文档指纹


class SmartDocumentTransformer:
    def __init__(self, model_name: str = "deepseek-r1:1.5b"):
        """
        初始化文档转换处理器
        :param model_name: Ollama模型名称，默认使用deepseek-r1:7b
        """
        self.llm = Ollama(
            model=model_name,
            temperature=0.3,  # 控制生成随机性
            num_ctx=2048  # 上下文窗口大小
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,  # 文本块大小
            chunk_overlap=200,  # 块间重叠字符
            length_function=len  # 长度计算函数
        )

    def load_documents(self, file_path: str) -> List[Document]:
        """
        加载单个文本文件
        :param file_path: 文件路径
        :return: LangChain文档对象列表
        """
        loader = TextLoader(file_path, encoding='utf-8')  # 显式指定UTF-8编码
        return loader.load()

    def transform_documents(self, docs: List[Document]) -> List[Document]:
        """
        执行文档转换流水线
        :param docs: 原始文档列表
        :return: 增强后的文档列表
        """
        # 1. 文本分块处理
        chunked_docs = self.text_splitter.split_documents(docs)

        # 2. 文档元数据增强
        enhanced_docs = []
        for doc in chunked_docs:
            # 生成内容指纹
            fingerprint = hashlib.md5(doc.page_content.encode()).hexdigest()

            # 构建增强元数据
            metadata = {
                **doc.metadata,
                "fingerprint": fingerprint,
                "chunk_size": len(doc.page_content),
                "processed_by": "deepseek-r1:7b"
            }

            # 3. 使用本地模型生成内容摘要
            summary = self.llm(f"为以下文本生成摘要：\n{doc.page_content}")

            # 创建新文档对象
            enhanced_docs.append(Document(
                page_content=f"摘要：{summary}\n\n原文：{doc.page_content}",
                metadata=metadata
            ))

        return enhanced_docs

    def process_file(self, file_path: str) -> List[Document]:
        """
        完整处理流程封装
        :param file_path: 输入文件路径
        :return: 转换后的文档列表
        """
        raw_docs = self.load_documents(file_path)
        return self.transform_documents(raw_docs)


if __name__ == "__main__":
    # 使用示例
    processor = SmartDocumentTransformer()

    # 处理示例文件（替换为实际路径）
    transformed = processor.process_file("data/32.txt")

    # 打印前3个处理结果
    for i, doc in enumerate(transformed[:3]):
        print(f"\n=== 处理结果 {i + 1} ===")
        print(f"元数据：{doc.metadata}")
        print(f"内容预览：{doc.page_content}...")
