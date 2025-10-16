from langchain.schema import BaseOutputParser
from langchain.llms import OpenAI
from langchain.schema import HumanMessage
from dotenv import load_dotenv
from langchain_core.callbacks import StreamingStdOutCallbackHandler
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="glm-4.5",  # 指定使用GLM-4.5模型
    temperature=0.7,  # 控制生成随机性(0-1,越大越有创意)
    streaming=True,  # 启用流式输出模式
    callbacks=[StreamingStdOutCallbackHandler()],  # 添加标准输出回调
    openai_api_key="d90cfa3a4eb44f06a84cee2633b8e0d0.k0PZlZEbz3InOqPd",  # 替换为实际API密钥
    openai_api_base="https://open.bigmodel.cn/api/paas/v4/"  # GLM专用API端点
)

text = "给生产杯子的公司取三个合适的中文名字,注意以逗号分隔符的方式输出"
messages = [HumanMessage(content=text)]
    
class CommaSeparatedListOutputParser12(BaseOutputParser):
    """将LLMs输出解析为逗号分隔的列表"""
    def parse(self, text: str):
        """解析LLMs调用的输出"""
        return text.strip().split(",")

if __name__ == "__main__":
    llms_response = llm.invoke(text)
    print(llms_response)
    print(CommaSeparatedListOutputParser12().parse(llms_response['content']))
    # 输出： ['杯子之家', '瓷杯工坊', '品质杯子']
