from langchain.prompts.example_selector import MaxMarginalRelevanceExampleSelector
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_community.llms import Ollama


def setup_components():
    """初始化模型和嵌入组件"""
    llm = Ollama(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434",
        temperature=0.7
    )

    embeddings = OllamaEmbeddings(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434"
    )

    return llm, embeddings


def create_mmr_selector(embeddings):
    """创建MMR示例选择器"""
    tech_examples = [
        {"question": "解释神经网络", "answer": "模仿生物神经网络的数学模型"},
        {"question": "什么是梯度下降", "answer": "通过计算损失函数梯度来优化模型参数的算法"},
        {"question": "监督学习与非监督学习的区别", "answer": "监督学习使用标注数据，非监督学习发现数据内在模式"},
        {"question": "CNN的主要特点", "answer": "局部连接、权值共享和池化操作"},
        {"question": "RNN适合处理什么数据", "answer": "序列数据如文本和时间序列"}
    ]

    example_template = """
    问题: {question}
    答案: {answer}
    """

    example_prompt = PromptTemplate(
        input_variables=["question", "answer"],
        template=example_template
    )

    return MaxMarginalRelevanceExampleSelector.from_examples(
        examples=tech_examples,
        embeddings=embeddings,
        vectorstore_cls=FAISS,
        example_prompt=example_prompt,
        k=3,  # 返回3个示例
        fetch_k=5  # 初始获取5个候选
    )


def run_demo():
    llm, embeddings = setup_components()
    selector = create_mmr_selector(embeddings)

    prompt_template = FewShotPromptTemplate(
        example_selector=selector,
        example_prompt=selector.example_prompt,
        prefix="作为AI技术专家，请参考以下相似问题回答",
        suffix="问题: {query}\n答案:",
        input_variables=["query"],
        example_separator="\n----------\n"
    )

    test_queries = [
        "详细解释LSTM网络",
        "机器学习中的过拟合现象",
        "对比CNN和RNN的优缺点"
    ]

    for query in test_queries:
        print(f"\n输入问题: {query}")
        selected = selector.select_examples({"query": query})
        print("选中的多样化示例:", selected)

        prompt = prompt_template.format(query=query)
        print("\n完整提示:\n", prompt)

        response = llm(prompt)
        print("\n模型回答:\n", response.strip())


if __name__ == "__main__":
    run_demo()
