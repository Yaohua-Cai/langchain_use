from langchain_community.llms import Ollama  # 导入Ollama本地模型接口
from langchain_core.prompts import ChatPromptTemplate  # 导入聊天提示词模板
from langchain_core.output_parsers import StrOutputParser  # 导入字符串输出解析器
from langchain_core.runnables import RunnablePassthrough  # 导入LCEL的组件传递工具

# 初始化本地Ollama模型 (使用deepseek-r1:1.5b模型)
llm = Ollama(
    model="deepseek-r1:1.5b",  # 指定模型名称
    temperature=0.7,  # 设置生成随机性(0-1)，值越高输出越随机
    stop=["<|im_end|>"]  # 设置停止标记，防止模型无限生成
)

# 创建基础提示词模板 (LCEL的核心组件)
simple_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的AI助手"),  # 系统角色设定
    ("user", "{question}")  # 用户输入占位符，变量名为question
])

# === 基础链式结构 (演示LCEL的核心功能) ===
basic_chain = (
        {"question": RunnablePassthrough()}  # 传递用户输入
        | simple_prompt  # 应用提示词模板
        | llm  # 传递给语言模型
        | StrOutputParser()  # 解析模型输出为字符串
)

# 创建文档处理提示词模板 (需包含context变量)
document_prompt = ChatPromptTemplate.from_messages([
    ("system", "根据以下上下文回答问题:\n\n{context}\n\n回答时请基于上下文内容"),  # 上下文变量
    ("user", "问题: {input}")  # 用户问题变量
])

# === 文档处理链结构 (演示LCEL组合能力) ===
document_chain = (
        {"context": RunnablePassthrough(), "input": RunnablePassthrough()}  # 传递上下文和输入
        | document_prompt  # 应用文档提示模板
        | llm  # 传递给语言模型
        | StrOutputParser()  # 解析输出为字符串
)


def main():
    # print("=== LCEL基础链演示 ===")
    # 执行基础链调用
    # simple_response = basic_chain.invoke("请用中文解释什么是LangChain表达式语言(LCEL)?")
    # print("基础链响应:\n", simple_response)

    # print("\n=== LCEL文档链演示 ===")
    # 模拟文档上下文数据
    context_data = """
    LangChain表达式语言(LCEL)是一种声明式语法，用于组合LangChain组件。
    主要优势包括：支持流式处理、异步操作、并行执行和自动追踪。
    初学者可以从简单的链式组合开始，逐步构建复杂的工作流。
    """

    # 执行文档链调用（传入上下文和问题）
    # document_response = document_chain.invoke({
    #     "context": context_data,
    #     "input": "LCEL的主要优势是什么？"
    # })
    # print("文档链响应:\n", document_response)

    print("\n=== LCEL链式组合演示 ===")
    # 创建组合链：基础链+文档链
    combined_chain = (
            basic_chain  # 第一级处理
            | document_chain  # 第二级处理
    )

    # 执行组合链调用
    combined_response = combined_chain.invoke({
        # "question": "请用中文解释什么是LangChain表达式语言(LCEL)?",
        # "question": "LCEL适合初学者吗?",
        # "context": context_data,
        "question": "LCEL适合初学者吗？"
    })
    print("组合链响应:\n", combined_response)


if __name__ == "__main__":
    print("LCEL演示程序开始运行...")
    print("提示：请确保Ollama服务已启动且deepseek-r1:1.5b模型已下载\n")
    main()
    print("\n演示完成！")
