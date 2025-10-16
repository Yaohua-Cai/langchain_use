from langchain.prompts.example_selector import SemanticSimilarityExampleSelector
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_ollama import OllamaLLM as Ollama


def initialize_components():
    """初始化LLM和嵌入模型"""
    # 初始化大语言模型
    llm = Ollama(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434",
        temperature=0.6
    )

    # 初始化嵌入模型（用于语义相似度计算）
    embeddings = OllamaEmbeddings(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434"
    )

    return llm, embeddings


def create_example_selector(embeddings):
    """创建语义相似性示例选择器"""
    # 定义示例数据集（包含query和answer键）
    examples = [
        {"query": "什么是机器学习", "answer": "让计算机从数据中学习模式的算法"},
        {"query": "解释神经网络", "answer": "模仿生物神经网络的数学模型"},
        {"query": "监督学习是什么", "answer": "使用标注数据训练模型的方法"},
        {"query": "无监督学习例子", "answer": "聚类和降维是典型应用"},
        {"query": "强化学习特点", "answer": "通过奖励机制学习决策策略"}
    ]

    # 定义示例格式化模板（用于生成向量的文本）
    example_template = "问题: {query}\n回答: {answer}"
    example_prompt = PromptTemplate(
        input_variables=["query", "answer"],
        template=example_template
    )

    # 生成用于向量存储的文本列表
    example_texts = [example_prompt.format(**example) for example in examples]

    # 创建FAISS向量库（关键：传入原始示例作为元数据）
    vectorstore = FAISS.from_texts(
        texts=example_texts,
        embedding=embeddings,
        metadatas=examples  # 保留原始示例的键值对
    )

    # 初始化示例选择器
    return SemanticSimilarityExampleSelector(
        vectorstore=vectorstore,
        k=2,  # 返回最相似的2个示例
        input_keys=["input"]
    )


def run_demo():
    """运行演示流程"""
    # 初始化组件
    llm, embeddings = initialize_components()

    # 创建示例选择器
    selector = create_example_selector(embeddings)

    # 定义示例格式化模板（用于最终提示词）
    example_prompt = PromptTemplate(
        input_variables=["query", "answer"],
        template="问题: {query}\n回答: {answer}"
    )

    # 定义FewShot提示模板
    prompt_template = FewShotPromptTemplate(
        example_selector=selector,
        example_prompt=example_prompt,
        prefix="你是一个AI技术专家，请参考以下类似问题的回答方式：",
        suffix="问题: {input}\n回答:",
        input_variables=["input"],
        example_separator="\n\n"
    )

    # 测试查询列表
    queries = [
        "深度学习的核心思想",
        "请解释卷积神经网络",
        "对比监督和无监督学习"
    ]

    # 处理每个查询
    for query in queries:
        print(f"\n===== 查询: {query} =====")

        # 获取相似示例
        selected_examples = selector.select_examples({"input": query})
        print("选中的参考示例:")
        for i, ex in enumerate(selected_examples, 1):
            print(f"示例 {i}: {ex}")

        # 生成提示词
        formatted_prompt = prompt_template.format(input=query)
        print("\n生成的提示词:")
        print("-" * 50)
        print(formatted_prompt)
        print("-" * 50)

        # 获取模型响应
        response = llm.invoke(formatted_prompt)
        print("\n模型响应:")
        print(response)
        print("\n" + "=" * 60)


if __name__ == "__main__":
    # 确保Ollama服务已启动（http://localhost:11434）
    run_demo()
