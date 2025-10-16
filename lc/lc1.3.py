from langchain_community.llms import Ollama
from typing import Optional, Dict, Any


class OllamaCompletionAPI:
    def __init__(self, model: str = "deepseek-r1:1.5b", **kwargs):
        """
        初始化Ollama文本补全API
        :param model: 模型名称
        :param kwargs: 模型参数(temperature, top_p等)
        """
        self.llm = Ollama(model=model, **kwargs)

    def complete(
            self,
            prompt: str,
            max_tokens: Optional[int] = 512,
            temperature: float = 0.7,
            **kwargs
    ) -> str:
        """
        文本补全方法
        :param prompt: 输入提示
        :param max_tokens: 最大生成token数
        :param temperature: 温度参数
        :return: 生成的文本
        """
        return self.llm(
            prompt,
            temperature=temperature,
            num_predict=max_tokens,
            **kwargs
        )

    def stream_complete(
            self,
            prompt: str,
            max_tokens: Optional[int] = 512,
            temperature: float = 0.7,
            **kwargs
    ):
        """
        流式文本补全生成器
        :param prompt: 输入提示
        :param max_tokens: 最大生成token数
        :param temperature: 温度参数
        :yield: 生成的文本块
        """
        for chunk in self.llm.stream(
                prompt,
                temperature=temperature,
                num_predict=max_tokens,
                **kwargs
        ):
            yield chunk


# 使用示例
if __name__ == "__main__":
    api = OllamaCompletionAPI(
        model="deepseek-r1:1.5b",
        top_p=0.9,
        repeat_penalty=1.1
    )

    # 同步补全
    result = api.complete("人工智能的未来发展将")
    print("同步补全结果:", result)

    # 流式补全
    print("\n流式补全结果:")
    for chunk in api.stream_complete("深度学习的主要应用领域包括"):
        print(chunk, end="", flush=True)
