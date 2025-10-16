from langchain.prompts import StringPromptTemplate
from typing import List, Dict, Any
from langchain_community.llms import Ollama


class OllamaCustomPrompt(StringPromptTemplate):
    """自定义Ollama专用提示模板"""
    template: str  # 基础模板
    input_variables: List[str]  # 输入变量
    model_name: str = "deepseek-r1:1.5b"  # 默认模型

    def format(self, **kwargs) -> str:
        """格式化提示词"""
        # 添加模型特定前缀
        kwargs["model_prefix"] = f"[{self.model_name}模型要求]"
        return self.template.format(**kwargs)

    def _prompt_type(self) -> str:
        return "ollama-custom-prompt"


# 使用示例
def main():
    # 1. 初始化本地Ollama模型
    llm = Ollama(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434",
        temperature=0.7
    )

    # 2. 创建自定义模板实例
    custom_template = OllamaCustomPrompt(
        template="{model_prefix}\n请以{role}身份回答：{question}",
        input_variables=["role", "question"],
        model_name="deepseek-r1:1.5b"
    )

    # 3. 格式化提示词
    formatted_prompt = custom_template.format(
        role="AI助手",
        question="解释神经网络的工作原理"
    )

    print("生成的提示词：\n", formatted_prompt)
    print("\n模型响应：\n", llm(formatted_prompt))


if __name__ == "__main__":
    main()
