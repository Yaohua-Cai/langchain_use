from langchain_community.llms import Ollama
from langchain_core.output_parsers import CommaSeparatedListOutputParser
from langchain_core.prompts import PromptTemplate


def main():
    # 初始化本地Ollama模型
    llm = Ollama(model="deepseek-r1:1.5b", temperature=0.7)

    # 创建逗号分隔列表解析器
    output_parser = CommaSeparatedListOutputParser()

    # 构建提示模板（包含格式指令）
    template = """将以下文本转换为逗号分隔的列表：
    {input_text}

    {format_instructions}"""

    prompt = PromptTemplate(
        template=template,
        input_variables=["input_text"],
        partial_variables={
            "format_instructions": output_parser.get_format_instructions()
        }
    )

    # 示例输入
    input_text = "苹果 香蕉 橙子 西瓜"

    # 构建处理链
    chain = prompt | llm | output_parser

    # 执行调用
    result = chain.invoke({"input_text": input_text})
    print("解析结果:", result)


if __name__ == "__main__":
    main()
