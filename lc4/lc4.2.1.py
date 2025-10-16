from langchain_community.llms import Ollama  # 导入Ollama本地模型接口
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  # 导入提示词模板和消息占位符
from langchain_core.output_parsers import StrOutputParser  # 导入字符串输出解析器
from langchain_core.runnables import RunnablePassthrough  # 导入LCEL组件传递工具
from langchain.memory import ConversationBufferMemory  # 导入对话记忆组件

# 初始化本地Ollama模型 (使用deepseek-r1:7b模型)
llm = Ollama(
    model="deepseek-r1:1.5b",  # 指定模型名称
    temperature=0.7,  # 控制生成随机性
    stop=["<|im_end|>"]  # 设置停止标记
)

# 创建对话记忆组件 (存储对话历史)
memory = ConversationBufferMemory(
    memory_key="chat_history",  # 记忆存储的键名
    return_messages=True  # 以消息列表形式返回历史记录
)

# 创建带记忆的提示词模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是专业AI助手，会记住对话历史"),  # 系统提示
    MessagesPlaceholder(variable_name="chat_history"),  # 历史消息占位符
    ("user", "{input}")  # 用户输入占位符
])

# 构建完整处理链 (LCEL语法)
chain = (
        RunnablePassthrough.assign(
            chat_history=lambda _: memory.load_memory_variables({})["chat_history"]
        )  # 加载记忆
        | prompt  # 应用提示模板
        | llm  # 调用语言模型
        | StrOutputParser()  # 解析输出
)


def process_input(user_input):
    """处理用户输入并维护记忆"""
    # 调用处理链
    response = chain.invoke({"input": user_input})
    # 保存当前交互到记忆
    memory.save_context({"input": user_input}, {"output": response})
    return response


def main():
    print("对话记忆系统已启动(输入'退出'结束)")
    while True:
        user_input = input("你: ")
        if user_input.lower() == "退出":
            break
        # 处理输入并获取响应
        response = process_input(user_input)
        print(f"AI: {response}")

    # 打印完整对话历史
    print("\n=== 对话历史 ===")
    for i, msg in enumerate(memory.chat_memory.messages):
        role = "用户" if i % 2 == 0 else "AI"
        print(f"{role}: {msg.content}")


if __name__ == "__main__":
    main()
