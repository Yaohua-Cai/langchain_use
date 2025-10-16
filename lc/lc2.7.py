from langchain_community.llms import Ollama
from langchain.prompts import FewShotPromptTemplate, PromptTemplate


def setup_ollama():
    """初始化Ollama本地模型连接"""
    return Ollama(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434",
        temperature=0.7,
        top_k=50
    )


def build_fewshot_template():
    """构建小样本学习提示模板"""
    # 示例样本集
    examples = [
        {
            "query": "如何用Python读取文件？",
            "answer": "使用open()函数：\nwith open('file.txt', 'r') as f:\n    content = f.read()"
        },
        {
            "query": "Python怎么创建虚拟环境？",
            "answer": "使用venv模块：\npython -m venv myenv\nsource myenv/bin/activate"
        }
    ]

    # 单个示例的格式化模板
    example_template = """
问题：{query}
回答：{answer}"""

    example_prompt = PromptTemplate(
        input_variables=["query", "answer"],
        template=example_template
    )

    # 最终提示词前缀和后缀
    prefix = """你是一个Python编程助手，请根据以下示例回答问题："""
    suffix = """
问题：{user_query}
回答："""

    return FewShotPromptTemplate(
        examples=examples,
        example_prompt=example_prompt,
        prefix=prefix,
        suffix=suffix,
        input_variables=["user_query"],
        example_separator="\n\n"
    )


def run_demo():
    llm = setup_ollama()
    fewshot_template = build_fewshot_template()

    # 用户新问题
    user_question = "Python如何安装第三方包？"
    full_prompt = fewshot_template.format(user_query=user_question)

    print("生成的完整提示词：\n", full_prompt)
    print("\n模型响应：\n", llm(full_prompt))


if __name__ == "__main__":
    run_demo()
