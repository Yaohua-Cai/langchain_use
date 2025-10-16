from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from typing import Optional
import logging


class DateTimeModel(BaseModel):
    """日期时间解析模型"""
    datetime: str = Field(..., description="ISO 8601格式的日期时间")
    original_text: Optional[str] = Field(None, description="原始时间描述文本")


def parse_time_description():
    # 初始化Ollama模型
    llm = Ollama(model="deepseek-r1:1.5b", temperature=0.3)

    # 创建解析器
    parser = PydanticOutputParser(pydantic_object=DateTimeModel)

    # 构建提示模板
    template = """将以下时间描述转换为标准ISO格式:
    输入: {time_description}

    要求: {format_instructions}"""

    prompt = PromptTemplate(
        template=template,
        input_variables=["time_description"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )

    # 示例输入
    time_description = "千禧年后第一个工作日"

    # 构建处理链
    chain = prompt | llm | parser

    try:
        result = chain.invoke({"time_description": time_description})
        print(f"解析成功: {result.datetime}")
    except Exception as e:
        logging.error(f"解析失败: {str(e)}")


if __name__ == "__main__":
    parse_time_description()
