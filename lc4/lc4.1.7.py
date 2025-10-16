from langchain.chains import StuffDocumentsChain, LLMChain
from langchain import PromptTemplate
from langchain.schema import Document
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.llms import QianfanLLMEndpoint
from langchain_community.llms.ollama import Ollama

# 初始化语言模型和文本分割器
llm = Ollama(
    model="deepseek-r1:7b",  # 指定模型名称
    temperature=0.3,  # 控制生成随机性(0-1)
    num_ctx=4096  # 上下文窗口大小
)
text_splitter = CharacterTextSplitter()

# 提供文档数据
raw_documents = """
该款智能手机配备了一块6.7英寸的超清液晶显示屏，分辨率高达3200x1440，显示效果极为出色。搭载了高通骁龙888处理器，运行速度非常快，能够流畅运行大多数应用和游戏。内置5000mAh大容量电池，续航能力强，支持快充技术，能在短时间内充满电池。拥有128GB的内部存储空间，可以存储大量的应用、照片和视频，同时支持扩展存储卡，最大可以扩展到1TB。后置有4800万像素的高清摄像头，支持8K视频录制和超清拍照，前置有2000万像素的自拍摄像头，自拍效果非常好。支持5G网络，下载速度非常快，网络信号稳定。还有许多其他功能，如面部解锁、指纹识别、防水防尘等，为用户提供了极为便捷的使用体验。
"""
# 分割文本
texts = text_splitter.split_text(raw_documents)
# 将分割后的文本转换为文档对象
docs = [Document(page_content=t) for t in texts[:1]]

# 设定文档格式的提示模板
document_prompt = PromptTemplate(
    input_variables=["page_content"],
    template="{page_content}"
)
document_variable_name = "page_content"

# 设定摘要的提示模板
prompt = PromptTemplate.from_template(
    "根据下面的内容生成摘要:\n\n{page_content}\n\n摘要内容以中文显示:"
)

# 创建LLMChain
llm_chain = LLMChain(llm=llm, prompt=prompt)

# 创建StuffDocumentsChain
chain = StuffDocumentsChain(
    llm_chain=llm_chain,
    document_prompt=document_prompt,
    document_variable_name=document_variable_name
)

# 运行链
summary = chain.run(docs)
print("原文")
print(texts)
print("摘要")
print(summary)