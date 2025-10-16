import asyncio
from typing import List
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


class AsyncOllamaHandler:
    """异步处理Ollama模型调用的封装类"""

    def __init__(self, model_name: str = "deepseek-r1:1.5b"):
        """
        初始化Ollama模型连接
        :param model_name: 模型名称，默认为deepseek-r1:1.5b
        """
        self.model = Ollama(
            model=model_name,
            base_url="http://localhost:11434",
            temperature=0.7,
            top_k=50,
            top_p=0.9,
            repeat_penalty=1.1
        )
        self.chain = self._build_chain()

    def _build_chain(self):
        """构建LangChain处理链"""
        prompt = ChatPromptTemplate.from_template("{input}")
        return prompt | self.model | StrOutputParser()

    async def generate_response(self, prompt: str) -> str:
        """异步生成单个响应"""
        return await self.chain.ainvoke({"input": prompt})

    async def batch_generate(self, prompts: List[str]) -> List[str]:
        """异步批量生成响应"""
        tasks = [self.generate_response(p) for p in prompts]
        return await asyncio.gather(*tasks)


async def main():
    # 初始化处理器
    ollama = AsyncOllamaHandler()

    # 示例问题集
    questions = [
        "用简单语言解释神经网络的工作原理",
        "写一个Python函数计算斐波那契数列",
        "生成3条关于人工智能的励志名言"
    ]

    # 异步批量获取结果
    print("开始异步请求...")
    results = await ollama.batch_generate(questions)

    # 打印结果
    for i, (q, r) in enumerate(zip(questions, results), 1):
        print(f"\n问题 {i}: {q}")
        print(f"回答 {i}: {r}\n{'=' * 50}")


if __name__ == "__main__":
    asyncio.run(main())
