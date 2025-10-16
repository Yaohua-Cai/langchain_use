from langchain.output_parsers import XMLOutputParser
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama


def setup_components():
    """初始化模型和解析器"""
    llm = Ollama(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434",
        temperature=0.4
    )

    parser = XMLOutputParser()
    return llm, parser


def create_prompt_template(parser):
    """创建XML格式提示模板"""
    template = """请将以下信息转换为规范的XML格式:
{format_instructions}

输入信息:
书名: {book_title}
作者: {author}
出版年份: {year}
简介: {description}
"""
    return PromptTemplate(
        template=template,
        input_variables=["book_title", "author", "year", "description"],
        partial_variables={
            "format_instructions": parser.get_format_instructions()
        }
    )


def run_demo():
    llm, parser = setup_components()
    prompt = create_prompt_template(parser)

    book_data = {
        "book_title": "人工智能导论",
        "author": "张明",
        "year": "2023",
        "description": "介绍AI基础理论和实践应用的教材"
    }

    formatted_prompt = prompt.format(**book_data)
    print("生成的提示:\n", formatted_prompt)

    raw_output = llm(formatted_prompt)
    print("\n模型原始输出:\n", raw_output)

    try:
        parsed = parser.parse(raw_output)
        print("\n解析结果:\n", parsed)
    except Exception as e:
        print(f"\n解析错误: {str(e)}")


if __name__ == "__main__":
    run_demo()
