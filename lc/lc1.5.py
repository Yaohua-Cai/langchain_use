from langchain.llms import Ollama
from langchain.cache import InMemoryCache
import langchain

# 初始化本地Ollama模型
llm = Ollama(
    model="deepseek-r1:1.5b",
    base_url="http://localhost:11434",
    temperature=0.7,
    top_p=0.9
)

# 设置全局内存缓存
langchain.llm_cache = InMemoryCache()


def query_with_cache(prompt: str):
    """带缓存的查询函数"""
    response = llm(prompt)
    print(f"Prompt: {prompt}")
    print(f"Response: {response}\n")
    return response


if __name__ == "__main__":
    # 首次查询会写入缓存
    query_with_cache("解释Transformer架构的核心思想")

    # 相同查询会直接从内存缓存读取
    query_with_cache("解释Transformer架构的核心思想")
