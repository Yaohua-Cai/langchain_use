# !/usr/bin/env python3
# -*- coding: utf-8 -*-

from langchain.document_loaders import TextLoader  # 文本加载器
from langchain.text_splitter import CharacterTextSplitter  # 字符分块器
from langchain.llms import Ollama  # 本地LLM接口
from langchain.prompts import PromptTemplate  # 提示词模板
from langchain.schema import Document  # 文档结构体
from typing import List
import logging


class LocalTextTranslator:
    def __init__(self, model_name: str = "deepseek-r1:1.5b"):
        """
        初始化翻译器
        :param model_name: 本地Ollama模型名称
        """
        # 配置日志记录
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )

        # 初始化本地模型（温度值设为0.3保证翻译稳定性）
        self.llm = Ollama(
            model=model_name,
            temperature=0.3
        )

        # 定义中英互译提示模板
        self.translate_prompt = PromptTemplate(
            input_variables=["text"],
            template="""
            请将以下文本从{source_lang}翻译为{target_lang}，保持专业术语准确且符合语言习惯：
            {text}

            只需输出翻译结果，不要包含额外说明。
            """
        )

        # 初始化文本分块器（适合翻译任务的小块处理）
        self.text_splitter = CharacterTextSplitter(
            chunk_size=500,  # 每块500字符
            chunk_overlap=50,  # 块间重叠50字符
            separator="\n"  # 按换行符分割
        )

    def load_text_file(self, file_path: str) -> List[Document]:
        """
        加载本地文本文件
        :param file_path: 文本文件路径
        :return: 文档对象列表
        """
        try:
            loader = TextLoader(file_path, encoding='utf-8')
            return loader.load()
        except Exception as e:
            logging.error(f"文件加载失败: {str(e)}")
            raise

    def translate_text(self, text: str, source_lang: str, target_lang: str) -> str:
        """
        执行单段文本翻译
        :param text: 待翻译文本
        :param source_lang: 源语言
        :param target_lang: 目标语言
        :return: 翻译结果
        """
        # 填充提示模板
        prompt = self.translate_prompt.format(
            text=text,
            source_lang=source_lang,
            target_lang=target_lang
        )

        # 调用本地模型生成翻译
        response = self.llm(prompt)
        return response.strip()

    def process_file(self, input_path: str, output_path: str,
                     source_lang: str = "中文",
                     target_lang: str = "英文") -> None:
        """
        完整文件翻译流程
        :param input_path: 输入文件路径
        :param output_path: 输出文件路径
        :param source_lang: 源语言类型
        :param target_lang: 目标语言类型
        """
        # 1. 加载原始文本
        docs = self.load_text_file(input_path)
        raw_text = docs[0].page_content  # 获取文档内容

        # 2. 文本分块处理
        chunks = self.text_splitter.split_text(raw_text)

        # 3. 逐块翻译并收集结果
        translated_chunks = []
        for i, chunk in enumerate(chunks):
            logging.info(f"正在处理第 {i + 1}/{len(chunks)} 块...")
            translated = self.translate_text(chunk, source_lang, target_lang)
            translated_chunks.append(translated)

        # 4. 合并结果并写入文件
        full_translation = "\n\n".join(translated_chunks)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(full_translation)
        logging.info(f"翻译完成！结果已保存至 {output_path}")


if __name__ == "__main__":
    # 使用示例
    translator = LocalTextTranslator()

    # 配置翻译任务（示例：中译英）
    translator.process_file(
        input_path="data/32.txt",  # 输入文件
        output_path="data/33.txt",  # 输出文件
        source_lang="中文",  # 源语言
        target_lang="英文"  # 目标语言
    )
