from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain.llms import Ollama
import time


class TimedStreamingCallback(StreamingStdOutCallbackHandler):
    """增强版流式回调处理器，带时间统计功能"""

    def __init__(self):
        super().__init__()
        self.start_time = None
        self.token_count = 0

    def on_llm_start(self, serialized, prompts, **kwargs):
        self.start_time = time.perf_counter()
        print(f"\n[模型推理开始]".ljust(50, '-'))

    def on_llm_new_token(self, token: str, **kwargs):
        self.token_count += 1
        super().on_llm_new_token(token, **kwargs)

    def on_llm_end(self, response, **kwargs):
        elapsed = time.perf_counter() - self.start_time
        print(f"\n[推理统计]".ljust(50, '-'))
        print(f"总耗时: {elapsed:.2f}s")
        print(f"生成token数: {self.token_count}")
        print(f"速度: {self.token_count / max(elapsed, 0.001):.1f} tokens/s")


def setup_ollama_with_streaming():
    """配置带流式输出的Ollama模型"""
    return Ollama(
        model="deepseek-r1:1.5b",
        callbacks=[TimedStreamingCallback()],
        base_url="http://localhost:11434",
        temperature=0.7,
        top_k=50,
        top_p=0.9,
        repeat_penalty=1.1
    )


if __name__ == "__main__":
    llm = setup_ollama_with_streaming()
    prompt = "请用通俗易懂的方式解释量子计算的基本原理"
    print(f"[用户提问] {prompt}")
    response = llm(prompt)
