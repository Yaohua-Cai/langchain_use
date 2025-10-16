# !/usr/bin/env python3
# -*- coding: utf-8 -*-

from langchain.document_loaders import TextLoader  # 文本文件加载器
from langchain.text_splitter import RecursiveCharacterTextSplitter  # 递归文本分割器
from langchain.embeddings import OllamaEmbeddings  # 本地嵌入模型
from langchain.vectorstores import FAISS  # 向量数据库
from langchain.llms import Ollama  # 本地LLM接口
from langchain.chains import RetrievalQA  # 检索增强生成链
from langchain.prompts import PromptTemplate  # 提示模板
import logging
import os


class LocalTextQASystem:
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

        # 初始化本地大语言模型（温度值0.5平衡创造性和准确性）
        self.llm = Ollama(
            model=model_name,
            temperature=0.5,
            num_ctx=4096,  # 上下文窗口大小
            top_k=40  # 采样参数
        )

        # 初始化文本嵌入模型（用于向量化文本）
        self.embeddings = OllamaEmbeddings(
            model=model_name,
            num_ctx=2048  # 嵌入模型上下文窗口
        )

        # 定义问答提示模板（优化中文回答质量）
        self.qa_prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""
            请基于以下上下文信息，用中文专业且有条理地回答用户问题：
            {context}

            问题：{question}
            回答要求：
            1. 保持术语准确性和专业性
            2. 使用分点说明（如适用）
            3. 包含关键数据或具体示例（如存在）
            4. 如上下文不包含答案，请明确说明"根据现有资料无法回答"
            """
        )

    def build_knowledge_base(self, file_path: str, persist_dir: str = "vector_db"):
        """
        构建本地知识库向量存储
        :param file_path: 文本文件路径
        :param persist_dir: 向量数据库存储目录
        """
        try:
            # 验证文件存在性
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"知识库文件不存在: {file_path}")

            # 1. 加载原始文本文件
            loader = TextLoader(file_path, encoding='utf-8')
            documents = loader.load()

            # 2. 中文优化文本分块（保留语义完整性）
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,  # 每个文本块800字符
                chunk_overlap=150,  # 块间重叠150字符
                separators=["\n\n", "\n", "。", "！", "？", "；"]  # 中文分句符
            )
            chunks = text_splitter.split_documents(documents)

            # 3. 创建FAISS向量存储（支持本地持久化）
            self.vectorstore = FAISS.from_documents(
                chunks,
                self.embeddings
            )

            # 保存向量数据库到本地
            if persist_dir:
                os.makedirs(persist_dir, exist_ok=True)
                self.vectorstore.save_local(persist_dir)

            logging.info(f"知识库构建完成，共处理{len(chunks)}个文本块")

        except Exception as e:
            logging.error(f"知识库构建失败: {str(e)}")
            raise

    def load_knowledge_base(self, persist_dir: str = "vector_db"):
        """
        加载已构建的本地知识库
        :param persist_dir: 向量数据库存储目录
        """
        try:
            self.vectorstore = FAISS.load_local(
                persist_dir,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            logging.info("知识库加载成功！")
        except Exception as e:
            logging.error(f"知识库加载失败: {str(e)}")
            raise

    def answer_question(self, question: str) -> str:
        """
        执行问答检索并生成回答
        :param question: 用户问题
        :return: 生成的回答内容
        """
        if not hasattr(self, 'vectorstore'):
            raise ValueError("请先构建或加载知识库")

        # 配置检索增强生成链
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",  # 简单文档合并方式
            retriever=self.vectorstore.as_retriever(
                search_type="similarity",  # 相似度检索
                search_kwargs={"k": 4}  # 返回前4个相关片段
            ),
            chain_type_kwargs={
                "prompt": self.qa_prompt,
                "verbose": True  # 显示详细处理过程
            },
            return_source_documents=True  # 返回参考文档
        )

        # 执行问答并记录性能
        import time
        start_time = time.time()

        result = qa_chain({"query": question})

        elapsed = time.time() - start_time
        logging.info(f"问答处理完成，耗时{elapsed:.2f}秒")

        # 格式化输出结果
        answer = result["result"]
        sources = list({doc.metadata.get('source', '') for doc in result["source_documents"]})

        return f"{answer}\n\n参考资料：{', '.join(sources)}"


if __name__ == "__main__":
    # 使用示例
    qa_system = LocalTextQASystem()

    # 首次使用需要构建知识库（后续可直接加载）
    qa_system.build_knowledge_base(
        file_path="data/31.txt",  # 替换为你的知识库文件
        persist_dir="my_vector_db"  # 向量数据库存储目录
    )

    # 后续使用可直接加载已有知识库
    # qa_system.load_knowledge_base(persist_dir="my_vector_db")

    # 交互式问答循环
    print("问答系统已就绪（输入q退出）")
    while True:
        question = input("\n请输入问题：")
        if question.lower() == 'q':
            break

        try:
            answer = qa_system.answer_question(question)
            print("\n系统回答：")
            print("-" * 60)
            print(answer)
            print("-" * 60)
        except Exception as e:
            print(f"处理出错: {str(e)}")
