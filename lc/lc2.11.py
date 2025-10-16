from langchain.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder
)
from langchain_community.llms import Ollama
from langchain.schema import SystemMessage, AIMessage, HumanMessage


def initialize_ollama():
    """初始化Ollama连接配置"""
    return Ollama(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434",
        temperature=0.6,
        top_p=0.9
    )


def build_dynamic_prompt():
    """构建带消息占位符的对话模板"""
    return ChatPromptTemplate.from_messages([
        SystemMessage(content="你是一个AI技术专家助手"),
        MessagesPlaceholder(variable_name="history"),
        HumanMessagePromptTemplate.from_template("{input}")
    ])


def run_conversation():
    llm = initialize_ollama()
    prompt_template = build_dynamic_prompt()

    # 模拟对话历史
    conversation_history = [
        AIMessage(content="你好！我是AI助手，请问有什么技术问题可以帮您？"),
        HumanMessage(content="请解释一下LangChain的MessagesPlaceholder功能")
    ]

    # 格式化提示词（注入历史消息和新输入）
    formatted_prompt = prompt_template.format_messages(
        history=conversation_history,
        input="能否给出具体使用示例？"
    )

    print("完整提示结构：")
    for msg in formatted_prompt:
        print(f"{msg.type}: {msg.content}")

    # 拼接消息内容用于Ollama输入
    full_prompt = "\n".join([m.content for m in formatted_prompt])
    response = llm(full_prompt)
    print("\n模型响应：\n", response)


if __name__ == "__main__":
    run_conversation()
