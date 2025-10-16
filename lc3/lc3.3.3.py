# 导入所需库
import json  # Python标准JSON库
from langchain.document_loaders import JSONLoader  # LangChain的JSON加载器
from langchain.llms import Ollama  # Ollama本地模型接口
from langchain.chains import LLMChain  # 链式调用组件
from langchain.prompts import PromptTemplate  # 提示词模板


def load_and_analyze_json(json_path: str):
    """
    加载并分析JSON文件的核心函数
    :param json_path: JSON文件路径
    """
    # 初始化JSON加载器（配置jq_schema提取特定字段）
    loader = JSONLoader(
        file_path=json_path,
        jq_schema=".",  # 使用"."表示解析整个JSON结构
        text_content=False,  # 不自动转换文本内容
        metadata_func=extract_metadata,  # 自定义元数据提取函数
        json_lines=False  # 是否为JSON Lines格式
    )

    # 加载JSON文档（返回Document对象列表）
    documents = loader.load()

    # 初始化Ollama本地模型
    llm = Ollama(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434",  # Ollama默认本地地址
        num_gpu = 1
    )

    # 创建JSON分析提示模板
    prompt = PromptTemplate(
        input_variables=["json_data"],
        template="""
        请分析以下JSON数据结构：
        {json_data}

        要求：
        1. 识别数据结构类型（对象/数组/混合）
        2. 统计字段数量和各类型分布
        3. 标注可能的数据质量问题
        4. 用中文输出结构化报告
        """
    )

    # 创建分析处理链
    analysis_chain = LLMChain(
        llm=llm,
        prompt=prompt,
        verbose=True
    )

    # 执行分析（取第一个文档内容）
    analysis_result = analysis_chain.run(json_data=documents[0].page_content)
    return analysis_result


def extract_metadata(record: dict, path: str) -> dict:
    """
    自定义元数据提取函数
    :param record: 当前处理的JSON记录
    :param path: JSON路径
    :return: 提取的元数据字典
    """
    return {
        "source_path": path,
        "record_type": type(record).__name__,
        "keys_count": len(record.keys()) if isinstance(record, dict) else len(record)
    }


if __name__ == "__main__":
    # 示例文件路径（替换为实际JSON文件）
    sample_json = "data/31.json"
    print("JSON分析报告：\n" + load_and_analyze_json(sample_json))
