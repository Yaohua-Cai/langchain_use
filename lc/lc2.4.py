from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate


def setup_ollama():
    return Ollama(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434",
        temperature=0.7
    )


def create_partial_prompt():
    template = """作为{role}，请用{style}风格回答：
问题：{question}

要求：
- 使用{language}
- 包含{examples}个示例
- 限制{word_limit}字"""

    return PromptTemplate(
        template=template,
        input_variables=["question", "word_limit"],
        partial_variables={
            "role": "AI助手",
            "style": "专业简明",
            "language": "中文",
            "examples": 2
        }
    )


def main():
    llm = setup_ollama()
    prompt = create_partial_prompt()

    # 使用部分填充的模板
    final_prompt = prompt.format(
        question="解释神经网络的工作原理",
        word_limit=200
    )

    print("生成的提示词：\n", final_prompt)
    print("\n模型响应：", llm(final_prompt))


if __name__ == "__main__":
    main()
