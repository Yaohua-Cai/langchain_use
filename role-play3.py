# 从langchain_core.prompts模块导入PromptTemplate类
# 这个类用于创建和管理基础提示模板
from langchain_core.prompts import PromptTemplate

# 使用PromptTemplate的from_template方法创建一个基础提示模板
# 模板内容是一个要求生成笑话的指令，包含两个占位符：
# {adjective} - 形容词，描述笑话类型
# {content} - 内容主题
prompt_template = PromptTemplate.from_template(
    "Tell me a {adjective} joke about {content}."
)

# 使用format方法填充模板中的占位符
# 将{adjective}替换为"funny"，{content}替换为"rabbit"
x = prompt_template.format(adjective="funny", content="rabbit")

# 打印格式化后的完整提示文本
print(x)

# 从langchain_core.prompts模块导入ChatPromptTemplate类
# 这个类专门用于创建对话式提示模板
from langchain_core.prompts import ChatPromptTemplate

# 使用ChatPromptTemplate的from_messages方法创建对话模板
# 参数是一个消息列表，每条消息是一个元组，包含：
# 1. 消息发送者类型(system/human/ai)
# 2. 消息内容(可以包含占位符)
chat_template = ChatPromptTemplate.from_messages(
    [
        # 系统消息：设置AI角色和名称(名称通过{name}动态指定)
        ("system", "You are a helpful AI bot. Your name is {name}."),
        # 人类用户的第一条消息(固定内容)
        ("human", "Hello, how are you doing?"),
        # AI的回复(固定内容)
        ("ai", "I'm doing well, thanks!"),
        # 人类用户的第二条消息(内容通过{user_input}动态指定)
        ("human", "{user_input}"),
    ]
)

# 使用format_messages方法填充对话模板中的占位符
# 将{name}替换为"Bob"，{user_input}替换为"What is your name?"
y = chat_template.format_messages(name="Bob", user_input="What is your name?")

# 打印格式化后的对话消息列表
print(y)