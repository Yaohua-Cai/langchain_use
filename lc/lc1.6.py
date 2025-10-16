from langchain.llms import Ollama
from langchain.cache import SQLiteCache
import langchain

# 初始化本地Ollama模型
llm = Ollama(
    model="deepseek-r1:1.5b",
    base_url="http://localhost:11434",  # Ollama默认端口
    temperature=0.7,
    top_p=0.9
)

# 设置全局LLM缓存（SQLite实现）
langchain.llm_cache = SQLiteCache(database_path=".langchain.db")


# 示例使用函数
def query_with_cache(prompt: str):
    response = llm(prompt)
    print(f"Response: {response}")
    return response


if __name__ == "__main__":
    # 首次查询会写入缓存
    query_with_cache("解释量子计算的基本原理")

    # 相同查询会直接从缓存读取
    query_with_cache("解释量子计算的基本原理")
