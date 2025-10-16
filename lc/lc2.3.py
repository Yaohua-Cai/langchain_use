from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate


def initialize_ollama():
    """初始化Ollama本地模型连接"""
    return Ollama(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434",
        temperature=0.7
    )


def create_dynamic_prompt():
    """创建带input_variables的PromptTemplate"""
    # 定义包含多个动态变量的模板
    template = """作为{role}，请回答关于{topic}的问题：
问题：{question}
要求：
- 使用{language}回答
- 包含{examples}个示例
- 限制在{length}字内"""

    # 创建PromptTemplate实例（仅指定input_variables）
    prompt = PromptTemplate(
        template=template,
        input_variables=["role", "topic", "question", "language", "examples", "length"],
        template_format="f-string"
    )
    return prompt


def run_example():
    llm = initialize_ollama()
    prompt_template = create_dynamic_prompt()

    # 动态填充所有变量
    formatted_prompt = prompt_template.format(
        role="AI专家",
        topic="机器学习",
        question="解释监督学习和无监督学习的区别",
        language="中文",
        examples=2,
        length="300"
    )

    print("生成的提示词：\n", formatted_prompt)
    print("\n模型响应：", llm(formatted_prompt))


if __name__ == "__main__":
    run_example()
