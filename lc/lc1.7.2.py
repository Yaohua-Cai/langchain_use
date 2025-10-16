from langchain.llms import Ollama
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

# 最简单的流式调用实现
llm = Ollama(
    model="deepseek-r1:1.5b",
    callbacks=[StreamingStdOutCallbackHandler()],  # 关键：添加流式回调
    base_url="http://localhost:11434"
)

# 执行流式生成
llm("请用一句话解释量子计算")
