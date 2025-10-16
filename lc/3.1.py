from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

# 1. 初始化本地Ollama模型（使用deepseek-r1:1.5b）
llm = Ollama(model="deepseek-r1:1.5b", temperature=0.3)
embeddings = OllamaEmbeddings(model="deepseek-r1:1.5b")

# 2. 准备对比测试的知识库文档（RAG组）
rag_docs = [
    Document(page_content="深度求索公司2023年发布了deepseek-r1系列模型"),
    Document(page_content="deepseek-r1.5b是15亿参数的开源模型，支持中英双语"),
    Document(page_content="RAG技术通过检索外部知识增强大模型回答的准确性"),
    Document(page_content="LangChain提供了RAG的标准化实现方案")
]


# 3. 创建纯LLM问答函数（非RAG对照组）
def pure_llm_qa(question):
    return llm.invoke(f"请回答：{question}")


# 4. 构建RAG流程
def setup_rag_chain(docs):
    # 文档处理
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    splits = text_splitter.split_documents(docs)

    # 向量存储
    vectorstore = FAISS.from_documents(splits, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 提示模板
    template = """基于以下上下文精确回答：
    上下文：{context}

    问题：{question}
    要求：如果上下文不相关请回答'我不知道'"""
    prompt = ChatPromptTemplate.from_template(template)

    # 构建链
    return (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )


# 5. 对比测试函数
def compare_answers(question):
    print(f"\n问题：{question}")

    # RAG回答
    rag_chain = setup_rag_chain(rag_docs)
    rag_answer = rag_chain.invoke(question)
    print(f"\n[RAG回答]：{rag_answer}")

    # 纯LLM回答
    pure_answer = pure_llm_qa(question)
    print(f"\n[纯模型回答]：{pure_answer}")


# 6. 测试案例
test_questions = [
    "deepseek-r1.5b是什么？",
    "RAG技术有什么优势？",
    "深度求索公司最新发布了什么产品？",
    "如何用Python实现RAG？"
]

if __name__ == "__main__":
    for q in test_questions:
        compare_answers(q)
        print("\n" + "=" * 50 + "\n")