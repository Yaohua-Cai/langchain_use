# !/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import logging
from datetime import datetime
from typing import List, Dict

# LangChain核心组件
from langchain.document_loaders import TextLoader  # 文本加载器
from langchain.text_splitter import RecursiveCharacterTextSplitter  # 递归文本分割器
from langchain.embeddings import OllamaEmbeddings  # 本地嵌入模型
from langchain.vectorstores import FAISS  # 向量数据库
from langchain.llms import Ollama  # 本地LLM接口
from langchain.chains import RetrievalQA  # 检索增强生成
from langchain.prompts import PromptTemplate  # 提示模板
from langchain.schema import Document  # 文档结构


class LocalQASystem:
    def __init__(self, model_name: str = "deepseek-r1:1.5b"):
        """
        初始化问答系统核心组件
        :param model_name: 本地Ollama模型名称
        """
        # 配置日志系统
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

        # 初始化本地大语言模型（配置优化参数）
        self.llm = Ollama(
            model=model_name,
            temperature=0.6,  # 平衡创造性和准确性
            num_ctx=4096,  # 上下文窗口
            top_k=50,  # 采样参数
            repeat_penalty=1.1  # 重复惩罚
        )

        # 初始化文本嵌入模型
        self.embeddings = OllamaEmbeddings(
            model=model_name,
            num_ctx=2048
        )

        # 定义问答提示模板（优化中文回答质量）
        self.qa_prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""
            基于以下上下文信息，用中文专业且有条理地回答用户问题：
            {context}

            问题：{question}
            回答要求：
            1. 保持术语准确性和专业性
            2. 使用分点说明（如适用）
            3. 如上下文不包含答案，请明确说明"根据资料无法回答"
            4. 回答结尾标注[由deepseek-r1:1.5b生成]
            """
        )

    def load_documents(self, file_path: str) -> List[Document]:
        """
        加载本地文本文件并预处理
        :param file_path: 文本文件路径
        :return: 文档对象列表
        """
        try:
            # 验证文件存在性
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"文件不存在: {file_path}")

            # 使用TextLoader加载文本（自动处理编码）
            loader = TextLoader(file_path, encoding='utf-8')
            documents = loader.load()

            # 中文优化文本分块
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,  # 每个文本块1000字符
                chunk_overlap=200,  # 块间重叠200字符
                separators=["\n\n", "\n", "。", "！", "？"]  # 中文分句符
            )
            return text_splitter.split_documents(documents)

        except Exception as e:
            self.logger.error(f"文档加载失败: {str(e)}")
            raise

    def build_knowledge_base(self, documents: List[Document], persist_dir: str = "vector_db"):
        """
        构建向量知识库并持久化
        :param documents: 文档列表
        :param persist_dir: 存储目录
        """
        try:
            # 创建FAISS向量存储
            self.vectorstore = FAISS.from_documents(
                documents,
                self.embeddings
            )

            # 持久化向量数据库
            os.makedirs(persist_dir, exist_ok=True)
            self.vectorstore.save_local(persist_dir)
            self.logger.info(f"知识库构建完成，共处理{len(documents)}个文档块")

        except Exception as e:
            self.logger.error(f"知识库构建失败: {str(e)}")
            raise

    def answer_question(self, question: str, output_file: str = None) -> Dict:
        """
        执行问答并可选保存结果
        :param question: 用户问题
        :param output_file: 结果保存路径
        :return: 包含回答和元数据的字典
        """
        if not hasattr(self, 'vectorstore'):
            raise ValueError("请先构建知识库")

        try:
            # 配置检索增强生成链
            qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=self.vectorstore.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 3}  # 检索前3个相关片段
                ),
                chain_type_kwargs={"prompt": self.qa_prompt},
                return_source_documents=True
            )

            # 执行问答
            start_time = datetime.now()
            result = qa_chain({"query": question})
            elapsed = (datetime.now() - start_time).total_seconds()

            # 构造结果字典
            response = {
                "question": question,
                "answer": result["result"],
                "sources": list(set(
                    doc.metadata.get("source", "未知")
                    for doc in result["source_documents"]
                )),
                "time_consumed": f"{elapsed:.2f}秒"
            }

            # 保存结果到文件
            if output_file:
                self._save_result(response, output_file)

            return response

        except Exception as e:
            self.logger.error(f"问答处理失败: {str(e)}")
            raise

    def _save_result(self, result: Dict, file_path: str):
        """
        保存问答结果到文件
        :param result: 结果字典
        :param file_path: 文件路径
        """
        try:
            with open(file_path, "a", encoding="utf-8") as f:
                f.write(f"\n\n=== {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n")
                f.write(f"问题: {result['question']}\n")
                f.write(f"回答: {result['answer']}\n")
                f.write(f"参考文档: {', '.join(result['sources'])}\n")
                f.write(f"处理耗时: {result['time_consumed']}")
            self.logger.info(f"结果已保存至 {file_path}")
        except Exception as e:
            self.logger.error(f"结果保存失败: {str(e)}")
            raise


if __name__ == "__main__":
    # 使用示例
    qa_system = LocalQASystem()

    # 1. 加载并构建知识库
    docs = qa_system.load_documents("data/31.txt")  # 替换为你的知识库文件
    qa_system.build_knowledge_base(docs, "my_vector_db")

    # 2. 执行问答并保存结果
    while True:
        question = input("\n请输入问题(输入q退出): ")
        if question.lower() == 'q':
            break

        try:
            # 回答并自动保存到qa_results.txt
            result = qa_system.answer_question(
                question,
                output_file="qa_results.txt"
            )

            # 打印结果
            print("\n回答：")
            print("-" * 60)
            print(result["answer"])
            print(f"\n[参考文档: {', '.join(result['sources'])}]")
            print(f"[处理耗时: {result['time_consumed']}]")
            print("-" * 60)

        except Exception as e:
            print(f"处理出错: {str(e)}")
