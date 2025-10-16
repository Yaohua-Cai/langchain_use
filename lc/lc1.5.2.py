from langchain.llms import Ollama
from langchain.cache import InMemoryCache
import langchain
import time

from langchain_community.chat_models import ChatOpenAI
from langchain_core.callbacks import StreamingStdOutCallbackHandler

# 初始化本地Ollama模型
llm = Ollama(
    model="deepseek-r1:1.5b",
    base_url="http://192.168.68.177:11434",
    temperature=0.7,
    top_p=0.9
)

# 设置全局内存缓存
langchain.llm_cache = InMemoryCache()


def query_with_cache(prompt: str, verbose=True):
    """带缓存的查询函数（含性能计时）"""
    start_time = time.perf_counter()

    # 执行查询（自动使用缓存机制）
    response = llm(prompt)

    elapsed = time.perf_counter() - start_time

    if verbose:
        print(f"Prompt: {prompt[:60]}...")
        print(f"Response: {response[:80]}...")
        print(f"↳ 耗时: {elapsed:.4f}秒")
        print("-" * 50)

    return response, elapsed


if __name__ == "__main__":
    # 测试提示词列表
    prompts = [
        "解释Transformer架构的核心思想",
        "量子计算如何改变传统加密算法？",
        "解释Transformer架构的核心的思想"  # 重复提示词测试缓存
    ]

    # 预热模型（首次调用可能较慢）
    print("正在预热模型...")
    query_with_cache("模型预热", verbose=False)
    print("预热完成\n" + "=" * 50)

    # 执行查询并比较性能
    total_no_cache = 0
    total_with_cache = 0

    for i, prompt in enumerate(prompts):
        print(f"查询 #{i + 1}:")
        _, elapsed = query_with_cache(prompt)

        if prompts.index(prompt) < i:  # 如果是重复查询
            total_with_cache += elapsed
        else:  # 首次查询
            total_no_cache += elapsed

    # 性能总结
    print("\n性能总结:")
    print(f"首次查询总耗时: {total_no_cache:.4f}秒")
    print(f"缓存查询总耗时: {total_with_cache:.4f}秒")
    if total_with_cache:
        print(f"性能提升: {total_no_cache / total_with_cache:.1f}倍")
    else:
        print("性能提升: ∞倍")

    # 缓存统计
    cache_info = langchain.llm_cache
    print(f"\n缓存统计: {len(cache_info._cache)} 条记录")
    print("示例缓存条目:")
    for key in list(cache_info._cache.keys())[:1]:
        print(f"  Key: {hash(key)}")
        print(f"  Value: {str(cache_info._cache[key])[:100]}...")
