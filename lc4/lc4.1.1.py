# !/usr/bin/env python3
# -*- coding: utf-8 -*-

# 导入LangChain核心模块
from langchain.chains import LLMChain  # LLM链式调用核心类
from langchain.prompts import PromptTemplate  # 提示词模板工具
from langchain_community.llms import Ollama  # Ollama本地模型接口
from langchain_community.document_loaders import TextLoader  # 文本加载器
from langchain_text_splitters import RecursiveCharacterTextSplitter  # 中文文本分割器

# 初始化本地Ollama模型（使用deepseek-r1:7b）
llm = Ollama(
    model="deepseek-r1:1.5b",  # 指定模型名称
    temperature=0.3,  # 控制生成随机性(0-1)
    num_ctx=4096  # 上下文窗口大小
)

# 定义提示词模板（控制模型回答格式）
prompt_template = """
请基于以下上下文回答问题：
{context}

问题：{question}
请用中文给出专业、详细的回答："""

# 创建PromptTemplate对象
prompt = PromptTemplate(
    input_variables=["context", "question"],  # 定义模板变量
    template=prompt_template,  # 绑定模板内容
    template_format="f-string"  # 使用f-string格式化
)

# 创建LLMChain链（组合提示词和模型）
qa_chain = LLMChain(
    llm=llm,  # 绑定本地模型
    prompt=prompt,  # 绑定提示模板
    verbose=True  # 显示详细执行日志
)


# 加载并处理文本文件
def load_and_process(file_path):
    # 使用TextLoader加载文本文件（自动处理编码）
    loader = TextLoader(file_path, encoding="utf-8")

    # 配置中文优化的文本分割器
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,  # 每个文本块最大字符数
        chunk_overlap=200,  # 块间重叠字符数
        separators=["\n\n", "\n", "。", "？", "！"]  # 中文分段分隔符
    )

    # 返回分割后的文档列表
    return text_splitter.split_documents(loader.load())


# 主函数
def main():
    # 加载文档（替换为你的文本文件路径）
    docs = load_and_process("data/55.txt")

    # 交互式问答循环
    while True:
        # 获取用户输入
        question = input("\n请输入问题(输入q退出)：")
        if question.lower() == 'q':
            break

        # 简单检索：使用第一个文档块作为上下文
        context = docs[0].page_content if docs else "无可用上下文"

        # 执行问答链
        result = qa_chain.invoke({
            "context": context,
            "question": question
        })

        # 输出结果
        print(f"\n[回答] {result['text']}")


if __name__ == "__main__":
    print("=== 本地知识问答系统 ===")
    print("正在加载模型和文档...")
    main()
