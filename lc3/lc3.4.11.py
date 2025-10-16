
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from langchain_community.document_loaders import TextLoader  # 文本加载器
from langchain_text_splitters import RecursiveCharacterTextSplitter  # 文本分割器
from langchain_community.vectorstores import FAISS  # 向量数据库
from langchain_community.embeddings import OllamaEmbeddings  # Ollama嵌入模型
from langchain_community.llms import Ollama  # Ollama语言模型
from langchain.chains import RetrievalQA  # 检索增强生成链

# 1. 加载文档
loader = TextLoader("./data/32.txt", encoding="utf-8")  # 加载UTF-8编码的文本文件
documents = loader.load()  # 将文档内容加载到内存

# 2. 分割文本
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,  # 每个块500字符
    chunk_overlap=100,  # 块间重叠100字符
    separators=["\n\n", "\n", "。", "？", "！"]  # 中文友好分隔符
)
splits = text_splitter.split_documents(documents)  # 执行分割

# 3. 创建向量存储
embeddings = OllamaEmbeddings(model="deepseek-r1:7b")  # 使用deepseek-r1:7b生成嵌入
vectorstore = FAISS.from_documents(splits, embeddings)  # 创建FAISS向量数据库
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})  # 配置检索器返回前3结果

# 4. 初始化语言模型
llm = Ollama(
    model="deepseek-r1:7b",  # 指定本地模型
    temperature=0.3,  # 控制生成随机性
    num_ctx=2048  # 上下文窗口大小
)

# 5. 创建问答链
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",  # 简单拼接上下文
    retriever=retriever,
    return_source_documents=True  # 返回源文档片段
)

# 6. 交互式问答
def interactive_query():
    print("文档检索系统已启动(输入q退出)")
    while True:
        query = input("\n请输入问题: ")
        if query.lower() == "q":
            break
        result = qa_chain({"query": query})  # 执行检索和生成
        print("\n回答:", result["result"])
        print("\n来源文档:")
        for i, doc in enumerate(result["source_documents"]):
            print(f"[{i+1}] {doc.page_content[:200]}...")  # 显示前200字符

if __name__ == "__main__":
    interactive_query()  # 启动交互界面
