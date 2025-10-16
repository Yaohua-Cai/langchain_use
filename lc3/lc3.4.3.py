from langchain.document_loaders import TextLoader  # 基础文档加载器
from langchain.schema import Document  # LangChain文档标准结构
from langchain.llms import Ollama  # Ollama本地模型接口
from typing import List, Dict, Any  # 类型提示支持
import json  # JSON格式处理
import re  # 正则表达式工具


class MetadataExtractor:
    def __init__(self, model_name: str = "deepseek-r1:1.5b"):
        """初始化元数据提取器"""
        self.llm = Ollama(
            model=model_name,
            temperature=0.1,  # 低随机性保证结果稳定
            num_ctx=4096  # 大上下文窗口处理长文本
        )
        self.predefined_fields = {  # 预定义元数据字段
            "author": "作者",
            "create_date": "创建日期",
            "keywords": "关键词",
            "summary": "摘要"
        }

    def load_text(self, file_path: str) -> Document:
        """加载文本文件并返回LangChain文档对象"""
        loader = TextLoader(file_path, encoding='utf-8')
        docs = loader.load()
        return docs[0]  # 取第一个文档

    def extract_metadata(self, text: str) -> Dict[str, Any]:
        """
        使用LLM提取结构化元数据
        :param text: 输入文本内容
        :return: 包含元数据的字典
        """
        # 构建元数据提取提示模板
        prompt = f"""请从以下文本中提取结构化元数据：
{text}

提取要求：
1. 识别作者信息（如无则标记为未知）
2. 推测文档创建时间（格式YYYY-MM-DD）
3. 列出5-8个关键词
4. 生成100字以内摘要

请用JSON格式返回，包含以下字段：
author, create_date, keywords, summary"""

        # 调用模型处理
        raw_output = self.llm(prompt)

        try:
            # 清理模型输出中的非JSON内容
            json_str = re.search(r'\{.*\}', raw_output, re.DOTALL).group()
            return json.loads(json_str)
        except Exception as e:
            print(f"元数据解析失败: {str(e)}")
            return {
                "author": "unknown",
                "create_date": "1970-01-01",
                "keywords": [],
                "summary": "摘要生成失败"
            }

    def process_file(self, file_path: str) -> Document:
        """
        完整处理流程：加载→提取→增强文档
        :param file_path: 文本文件路径
        :return: 包含元数据的增强文档
        """
        # 1. 加载原始文档
        doc = self.load_text(file_path)

        # 2. 提取元数据
        metadata = self.extract_metadata(doc.page_content)

        # 3. 合并元数据（保留原始元数据）
        enhanced_metadata = {**doc.metadata, **metadata}

        # 4. 创建增强后的文档对象
        return Document(
            page_content=doc.page_content,
            metadata=enhanced_metadata
        )


if __name__ == "__main__":
    # 使用示例
    extractor = MetadataExtractor()

    # 处理示例文件（替换为实际路径）
    sample_file = "data/32.txt"
    result = extractor.process_file(sample_file)

    # 打印结果
    print("=== 提取的元数据 ===")
    print(json.dumps(result.metadata, indent=2, ensure_ascii=False))
    print("\n=== 内容前400字 ===")
    print(result.page_content[:400] + "...")