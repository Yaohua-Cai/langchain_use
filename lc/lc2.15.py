from langchain.prompts.example_selector import NGramOverlapExampleSelector
from langchain.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_community.llms import Ollama


def initialize_llm():
    """初始化本地Ollama模型"""
    return Ollama(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434",
        temperature=0.5
    )


def create_ngram_selector():
    """创建N-gram重叠示例选择器"""
    examples = [
        {"query": "Python的GIL是什么", "answer": "全局解释器锁，限制多线程并行执行的机制"},
        {"query": "解释Python中的装饰器", "answer": "用于修改或扩展函数行为的语法糖"},
        {"query": "Python列表和元组的区别", "answer": "列表可变，元组不可变"},
        {"query": "Python的with语句作用", "answer": "上下文管理协议，自动资源管理"},
        {"query": "Python的__init__方法", "answer": "类实例化时的初始化方法"}
    ]

    example_template = """
    问题: {query}
    回答: {answer}
    """

    example_prompt = PromptTemplate(
        input_variables=["query", "answer"],
        template=example_template
    )

    return NGramOverlapExampleSelector(
        examples=examples,
        example_prompt=example_prompt,
        threshold=0.3,  # 重叠阈值(0-1)
        ngram_size=2  # 使用2-gram
    )


def run_demo():
    llm = initialize_llm()
    selector = create_ngram_selector()

    prompt_template = FewShotPromptTemplate(
        example_selector=selector,
        example_prompt=selector.example_prompt,
        prefix="你是一个Python专家，请参考类似问题的回答方式",
        suffix="问题: {input}\n回答:",
        input_variables=["input"],
        example_separator="\n---\n"
    )

    test_questions = [
        "Python的多线程怎么用",
        "解释@staticmethod装饰器",
        "Python字典的实现原理"
    ]

    for question in test_questions:
        print(f"\n输入问题: {question}")
        selected = selector.select_examples({"input": question})
        print("选中的示例:", selected)

        prompt = prompt_template.format(input=question)
        print("\n完整提示:", prompt)

        response = llm(prompt)
        print("\n模型回答:", response.strip())


if __name__ == "__main__":
    run_demo()
