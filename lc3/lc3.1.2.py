from langchain_community.document_loaders import PyPDFLoader

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_community.llms import OpenAI
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain_openai import ChatOpenAI  # OpenAI兼容的聊天模型接口
import os

# 1. 加载PDF文件
print(1235)
loader = PyPDFLoader("data/test2.pdf")
documents = loader.load()
print(1236)

# 2. 文本分割
print(123)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
texts = text_splitter.split_documents(documents)
print(124)

# 3. 创建向量存储
print(12)
embeddings = HuggingFaceEmbeddings(model_name="shibing624/text2vec-base-chinese")
db = FAISS.from_documents(texts, embeddings)
print(23)

# 4. 配置GLM-4.5模型
llm = ChatOpenAI(
    model="glm-4.5",  # 指定使用GLM-4.5模型
    temperature=0.7,  # 控制生成随机性(0-1,越大越有创意)
    streaming=True,  # 启用流式输出模式
    # callbacks=[StreamingStdOutCallbackHandler()],  # 添加标准输出回调
    openai_api_key=os.environ.get("Zhipu_API_KEY"),  # 替换为实际API密钥
    openai_api_base="https://open.bigmodel.cn/api/paas/v4/"  # GLM专用API端点
)

# 5. 创建检索增强生成链
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=db.as_retriever(),
    return_source_documents=True
)

# 6. 使用示例
query = "每周上几天班？上下班时间是？"
result = qa_chain({"query": query})
print(result["result"])
