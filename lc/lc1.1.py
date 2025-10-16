
from langchain_community.llms import Ollama

# 初始化Ollama本地模型
llm = Ollama(
    model="deepseek-r1:1.5b",  # Ollama中部署的模型名称
    temperature=0.7,          # 控制生成随机性
    top_p=0.9,               # 核采样概率
    repeat_penalty=1.1       # 重复惩罚系数
)

# 使用示例
prompt = "请用简单语言解释神经网络的工作原理"
response = llm.invoke(prompt)
print(response)

# 流式输出示例
print("\n流式输出演示:")
for chunk in llm.stream("如何学习Python编程？"):
    print(chunk, end="", flush=True)
