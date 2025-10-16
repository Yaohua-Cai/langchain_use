from langchain.prompts import ChatPromptTemplate, HumanMessagePromptTemplate
from langchain_community.llms import Ollama
from langchain.schema import SystemMessage


def setup_ollama():
    """初始化Ollama连接"""
    return Ollama(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434",
        temperature=0.7,
        top_k=40
    )


def build_chat_template():
    """构建对话提示模板"""
    system_template = "你是一个专业的{role}助手，请用{style}风格回答问题"
    human_template = "请解释以下概念：{concept}"

    return ChatPromptTemplate.from_messages([
        SystemMessage(content=system_template),
        HumanMessagePromptTemplate.from_template(human_template)
    ])


def run_chat_example():
    llm = setup_ollama()
    prompt_template = build_chat_template()

    # 格式化提示词
    formatted_prompt = prompt_template.format_messages(
        role="AI技术",
        style="简明易懂",
        concept="神经网络"
    )

    print("生成的提示消息：")
    for msg in formatted_prompt:
        print(f"{msg.type}: {msg.content}")

    # 调用模型
    response = llm(formatted_prompt[0].content + "\n" + formatted_prompt[1].content)
    print("\n模型响应：\n", response)


if __name__ == "__main__":
    run_chat_example()
