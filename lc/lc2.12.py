from langchain.prompts.example_selector import LengthBasedExampleSelector
from langchain.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_community.llms import Ollama


def initialize_ollama():
    """初始化Ollama连接"""
    return Ollama(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434",
        temperature=0.7
    )


def create_example_selector():
    """创建基于长度的示例选择器"""
    examples = [
        {"input": "LangChain是什么", "output": "LangChain是用于开发LLM应用的框架"},
        {"input": "Ollama怎么用", "output": "Ollama是本地运行大模型的工具"},
        {"input": "MessagesPlaceholder功能", "output": "用于管理对话历史的占位符"},
        {"input": "ExampleSelector作用", "output": "动态选择最相关的示例"}
    ]

    example_template = """
    输入: {input}
    输出: {output}
    """

    example_prompt = PromptTemplate(
        input_variables=["input", "output"],
        template=example_template
    )

    return LengthBasedExampleSelector(
        examples=examples,
        example_prompt=example_prompt,
        max_length=300  # 最大字符数限制
    )


def run_demo():
    llm = initialize_ollama()
    selector = create_example_selector()

    dynamic_prompt = FewShotPromptTemplate(
        example_selector=selector,
        example_prompt=selector.example_prompt,
        prefix="你是一个AI助手，请根据示例回答问题",
        suffix="输入: {question}\n输出:",
        input_variables=["question"],
        example_separator="\n\n"
    )

    # 测试不同长度的问题
    questions = [
        "解释LangChain",  # 短问题将显示更多示例
        "请详细说明如何在本地Ollama环境中使用LengthBasedExampleSelector实现动态示例选择功能"  # 长问题将减少示例
    ]

    for question in questions:
        formatted = dynamic_prompt.format(question=question)
        print(f"\n生成的提示词（长度：{len(formatted)}）:\n{formatted}")
        print("\n模型响应:", llm(formatted))


if __name__ == "__main__":
    run_demo()
