from langchain_community.chat_models import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from typing import List, Dict, Union, Optional


class OllamaChatCompletion:
    def __init__(self, model: str = "deepseek-r1:1.5b", **kwargs):
        """
        初始化对话补全API
        :param model: 模型名称
        :param kwargs: 模型参数(temperature, top_p等)
        """
        self.chat = ChatOllama(model=model, **kwargs)

    def create(
            self,
            messages: List[Dict[str, str]],
            temperature: float = 0.7,
            max_tokens: Optional[int] = 512,
            **kwargs
    ) -> str:
        """
        创建对话补全
        :param messages: 消息历史 [{"role": "user", "content": "..."}, ...]
        :param temperature: 温度参数
        :param max_tokens: 最大生成token数
        :return: AI回复内容
        """
        langchain_messages = []
        for msg in messages:
            if msg["role"] == "system":
                langchain_messages.append(SystemMessage(content=msg["content"]))
            else:
                langchain_messages.append(HumanMessage(content=msg["content"]))

        return self.chat.invoke(
            langchain_messages,
            temperature=temperature,
            num_predict=max_tokens,
            **kwargs
        ).content

    def stream_create(
            self,
            messages: List[Dict[str, str]],
            temperature: float = 0.7,
            max_tokens: Optional[int] = 512,
            **kwargs
    ):
        """
        流式对话补全生成器
        :param messages: 消息历史
        :param temperature: 温度参数
        :param max_tokens: 最大生成token数
        :yield: 生成的文本块
        """
        langchain_messages = []
        for msg in messages:
            if msg["role"] == "system":
                langchain_messages.append(SystemMessage(content=msg["content"]))
            else:
                langchain_messages.append(HumanMessage(content=msg["content"]))

        for chunk in self.chat.stream(
                langchain_messages,
                temperature=temperature,
                num_predict=max_tokens,
                **kwargs
        ):
            yield chunk.content


if __name__ == "__main__":
    # 使用示例
    chat_api = OllamaChatCompletion(
        model="deepseek-r1:1.5b",
        top_p=0.9,
        repeat_penalty=1.1
    )

    # 同步对话示例
    messages = [
        {"role": "system", "content": "你是一个AI助手"},
        {"role": "user", "content": "解释量子计算的基本概念"}
    ]
    response = chat_api.create(messages)
    print("AI回复:", response)

    # 流式对话示例
    print("\n流式对话:")
    for chunk in chat_api.stream_create(messages):
        print(chunk, end="", flush=True)
