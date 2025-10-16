from langchain.memory import ConversationBufferMemory, ConversationSummaryMemory

# 初始化语言模型实例
from langchain_community.llms.ollama import Ollama

# 初始化语言模型和文本分割器
llm = Ollama(
    model="deepseek-r1:1.5b",  # 指定模型名称
    temperature=0.3,  # 控制生成随机性(0-1)
    num_ctx=4096  # 上下文窗口大小
)

memory = ConversationBufferMemory(return_messages=True)
#历史聊天信息
memory.save_context({"input": "你好"}, {"output": "很高兴为你服务"})

memory.load_memory_variables({})

from langchain_community.llms import QianfanLLMEndpoint
from langchain.chains import ConversationChain


conversation = ConversationChain(
    llm=llm,
    verbose=True,
    memory=ConversationBufferMemory()
)
# conversation.predict(input="我是3月1日买的手机，订单号忘记了")
# conversation.predict(input="如何退货")
# conversation.predict(input="如何查找订单号？")

from langchain.memory import ConversationBufferWindowMemory
#只保存最近K次的聊天信息
#设置k=2 意思是获取聊天历史中最近的两条记录
memory = ConversationBufferWindowMemory( k=2)
memory.save_context({"input": "记录1:如何退货"}, {"output": "您需要查看该商家的退货政策,根据订单号退货"})
memory.save_context({"input": "记录2:我是3月1日买的手机，订单号忘记了"}, {"output": "通过网站使用电话号码进行搜索"})
memory.save_context({"input": "记录3:如何查找订单号？"}, {"output": "在订单确认电子邮件中找到订单号"})

memory.load_memory_variables({})

conversation_with_summary = ConversationChain(
    llm=llm,

    memory=memory,
    verbose=True
)
conversation_with_summary.predict(input="记录4:我的订单号是12345")

conversation_with_summary.predict(input="我这里出现一些状况?")

conversation_with_summary.predict(input="我的wifi坏了?")

conversation_with_summary.predict(input="如何才能解决?")

conversation_with_summary.predict(input="谢谢你的帮助，我会去试试?")
