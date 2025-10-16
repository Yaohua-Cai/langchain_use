from typing import List
from langchain.output_parsers import StructuredOutputParser, ResponseSchema
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama
from pydantic import BaseModel, Field, validator
import json


# 定义Pydantic数据模型用于二次验证
class BookSchema(BaseModel):
    title: str = Field(..., description="书籍标题")
    author: str = Field(..., description="作者姓名")
    year: int = Field(..., description="出版年份")
    genres: List[str] = Field(..., description="书籍分类标签")
    rating: float = Field(..., description="豆瓣评分")

    @validator('year')
    def validate_year(cls, v):
        if v < 1800 or v > 2100:
            raise ValueError("出版年份应在1800-2100之间")
        return v


def initialize_components():
    """初始化模型和解析器"""
    # 定义响应模式
    response_schemas = [
        ResponseSchema(
            name="title",
            description="书籍标题",
            type="string"
        ),
        ResponseSchema(
            name="author",
            description="作者姓名",
            type="string"
        ),
        ResponseSchema(
            name="year",
            description="出版年份",
            type="integer"
        ),
        ResponseSchema(
            name="genres",
            description="书籍分类标签",
            type="List[string]"
        ),
        ResponseSchema(
            name="rating",
            description="豆瓣评分",
            type="float"
        )
    ]

    # 初始化Ollama模型
    llm = Ollama(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434",
        temperature=0.5,
        top_k=50
    )

    # 创建解析器
    parser = StructuredOutputParser.from_response_schemas(response_schemas)

    return llm, parser


def create_prompt_template(parser):
    """创建结构化提示模板"""
    template = """请将以下书籍信息转换为严格符合要求的JSON格式:
{format_instructions}

输入信息:
{book_info}

请确保:
1. 年份为整数
2. 评分为浮点数
3. 分类为字符串列表
"""
    return PromptTemplate(
        template=template,
        input_variables=["book_info"],
        partial_variables={
            "format_instructions": parser.get_format_instructions()
        }
    )


def process_output(raw_output: str, parser):
    """处理模型输出并进行验证"""
    try:
        # 第一层解析
        parsed = parser.parse(raw_output)

        # 第二层Pydantic验证
        validated = BookSchema(**parsed)

        return validated.dict()
    except Exception as e:
        print(f"解析/验证失败: {str(e)}")
        print(f"原始输出:\n{raw_output}")
        return None


def main():
    llm, parser = initialize_components()
    prompt = create_prompt_template(parser)

    test_cases = [
        "《三体》刘慈欣著，2008年出版，科幻/小说类，豆瓣9.3分",
        "Python编程：从入门到实践 Eric Matthes作品，2016年发行，编程/教育类图书，评分8.9",
        "百年孤独 加西亚·马尔克斯 1967年 魔幻现实主义小说 评分9.2"
    ]

    for case in test_cases:
        print(f"\n处理案例: {case}")
        formatted_prompt = prompt.format(book_info=case)
        raw_output = llm(formatted_prompt)

        result = process_output(raw_output, parser)
        if result:
            print("结构化结果:")
            print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
