
from langchain_community.embeddings import OllamaEmbeddings
from langchain_core.documents import Document

def main():
    # 初始化Ollama嵌入模型（使用本地运行的deepseek-r1:1.5b）
    embeddings = OllamaEmbeddings(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434"  # Ollama默认本地地址
    )

    # 示例文本
    texts = [
        "LangChain是一个强大的AI应用开发框架",
        "Ollama支持在本地运行大型语言模型",
        "文本嵌入可以将文字转换为向量表示"
    ]

    # 生成嵌入向量
    vectors = embeddings.embed_documents(texts)
    print(f"生成 {len(vectors)} 个嵌入向量，维度：{len(vectors[0])}")

    # 单个文本嵌入
    query = "什么是文本嵌入？"
    query_vector = embeddings.embed_query(query)
    print(f"查询向量维度：{len(query_vector)}")

    # 结合LangChain文档使用
    docs = [Document(page_content=text) for text in texts]
    doc_vectors = embeddings.embed_documents([doc.page_content for doc in docs])
    print("第一个文档的嵌入向量示例：", doc_vectors[0][:5])  # 显示前5维

if __name__ == "__main__":
    main()
