
from langchain.chat_models import ChatOpenAI
from dotenv import load_dotenv
from langchain_community.llms.ollama import Ollama
from langchain_core.callbacks import StreamingStdOutCallbackHandler
from langchain_core.messages import HumanMessage

# 加载环境变量
load_dotenv()

llm1 = Ollama(model="deepseek-r1:7b", temperature=0.3)

llm2 = ChatOpenAI(
    model="glm-4.1v-thinking-flashx",  # 指定使用GLM-4.5模型
    temperature=0.7,  # 控制生成随机性(0-1,越大越有创意)
    streaming=True,  # 启用流式输出模式
    callbacks=[StreamingStdOutCallbackHandler()],  # 添加标准输出回调
    openai_api_key="5d7d4b02a3c641899c9218e75a465957.UvmOxYQrUP09jmRt",  # 替换为实际API密钥
    openai_api_base="https://open.bigmodel.cn/api/paas/v4/"  # GLM专用API端点
)

text = "给生产杯子的公司取一个名字。"
messages = [HumanMessage(content=text)]


if __name__ == "__main__":
    # print(llm1.invoke(text))

    print(llm2.invoke(messages))
    