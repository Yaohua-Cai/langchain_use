import sqlite3
import time
from pathlib import Path
from langchain.llms import Ollama
from langchain.cache import SQLiteCache
import langchain


class OllamaCacheBenchmark:
    def __init__(self):
        self.db_path = "ollama_cache.db"
        self._setup_cache()
        self.llm = Ollama(
            model="deepseek-r1:1.5b",
            base_url="http://localhost:11434",
            temperature=0.7
        )

    def _setup_cache(self):
        """初始化SQLite缓存数据库"""
        Path(self.db_path).unlink(missing_ok=True)
        langchain.llm_cache = SQLiteCache(database_path=self.db_path)

    def _query_with_stats(self, prompt, is_repeat=False):
        """执行查询并返回耗时和响应"""
        start_time = time.perf_counter()
        response = self.llm(prompt)
        elapsed = time.perf_counter() - start_time

        if is_repeat:
            cache_status = "✅" if elapsed < 0.01 else "❌"
            print(f"[缓存查询] {prompt[:30]}... | 耗时: {elapsed:.4f}s {cache_status}")
        else:
            print(f"[首次查询] {prompt[:30]}... | 耗时: {elapsed:.4f}s")

        return response, elapsed

    def run_benchmark(self, prompts, repeat_count=2):
        """执行性能测试"""
        print("=" * 50 + "\n开始性能基准测试\n" + "=" * 50)

        # 首次查询（填充缓存）
        first_run_times = []
        for prompt in prompts:
            _, elapsed = self._query_with_stats(prompt)
            first_run_times.append(elapsed)

        # 重复查询（测试缓存）
        cached_times = []
        for i in range(repeat_count):
            print(f"\n--- 第{i + 1}轮缓存测试 ---")
            for prompt in prompts:
                _, elapsed = self._query_with_stats(prompt, is_repeat=True)
                cached_times.append(elapsed)

        # 性能分析
        avg_first = sum(first_run_times) / len(first_run_times)
        avg_cached = sum(cached_times) / len(cached_times)

        print("\n" + "=" * 50 + "\n性能分析结果\n" + "=" * 50)
        print(f"平均首次查询耗时: {avg_first:.4f}s")
        print(f"平均缓存查询耗时: {avg_cached:.4f}s")
        print(f"性能提升倍数: {avg_first / avg_cached:.1f}x")
        print(f"缓存命中率: {sum(t < 0.01 for t in cached_times) / len(cached_times):.0%}")


if __name__ == "__main__":
    benchmark = OllamaCacheBenchmark()

    test_prompts = [
        "解释Transformer架构中的自注意力机制",
        "用Python实现快速排序算法",
        "说明梯度消失问题的成因和解决方案",
        "解释量子计算对密码学的影响"
    ]

    benchmark.run_benchmark(test_prompts)
