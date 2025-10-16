import json
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama


class PromptSerializer:
    """提示词模板序列化工具类"""

    @staticmethod
    def serialize(prompt: PromptTemplate) -> str:
        """序列化提示词模板"""
        return json.dumps({
            "template": prompt.template,
            "input_variables": prompt.input_variables
        })

    @staticmethod
    def deserialize(serialized: str) -> PromptTemplate:
        """反序列化提示词模板"""
        data = json.loads(serialized)
        return PromptTemplate(
            template=data["template"],
            input_variables=data["input_variables"]
        )


def main():
    # 1. 初始化本地Ollama模型
    llm = Ollama(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434"
    )

    # 2. 创建原始提示词模板
    original_prompt = PromptTemplate(
        input_variables=["topic", "level"],
        template="用{level}级别解释{topic}的概念"
    )

    # 3. 序列化模板
    serialized = PromptSerializer.serialize(original_prompt)
    print(f"序列化结果:\n{serialized}")

    # 4. 反序列化模板
    restored_prompt = PromptSerializer.deserialize(serialized)

    # 5. 使用恢复的模板
    formatted = restored_prompt.format(
        topic="量子计算",
        level="初学者"
    )
    print(f"\n格式化后的提示词:\n{formatted}")
    print("\n模型响应:\n", llm(formatted))


if __name__ == "__main__":
    main()
