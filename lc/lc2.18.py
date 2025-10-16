from enum import Enum
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama
from langchain.output_parsers import EnumOutputParser


class Colors(Enum):
    RED = "红色"
    GREEN = "绿色"
    BLUE = "蓝色"
    YELLOW = "黄色"


def setup_parser():
    """初始化枚举解析器和Ollama模型"""
    parser = EnumOutputParser(enum=Colors)

    llm = Ollama(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434",
        temperature=0.3
    )

    return parser, llm


def create_prompt_template(parser):
    """创建带有格式指令的提示模板"""
    template = """请从以下颜色中选择最符合描述的选项:
{format_instructions}

描述: {color_description}
"""
    return PromptTemplate(
        template=template,
        input_variables=["color_description"],
        partial_variables={
            "format_instructions": parser.get_format_instructions()
        }
    )


def run_demo():
    parser, llm = setup_parser()
    prompt = create_prompt_template(parser)

    descriptions = [
        "代表热情和危险的色彩",
        "自然界中最常见的植物颜色",
        "晴朗天空的典型颜色",
        "象征阳光和警示的颜色"
    ]

    for desc in descriptions:
        formatted_prompt = prompt.format(color_description=desc)
        print(f"\n描述: {desc}")
        print("生成的提示:", formatted_prompt)

        raw_output = llm(formatted_prompt)
        print("模型原始输出:", raw_output)

        try:
            parsed = parser.parse(raw_output)
            print("解析结果:", parsed)
        except Exception as e:
            print(f"解析失败: {str(e)}")


if __name__ == "__main__":
    run_demo()
