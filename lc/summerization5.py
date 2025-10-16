# 导入Ollama本地聊天模型接口（需提前安装ollama服务）
from langchain_community.chat_models import ChatOllama
# 导入聊天提示词模板工具（支持结构化变量插入）
from langchain_core.prompts import ChatPromptTemplate
# 导入并行执行器（可同时运行多个处理链）
from langchain_core.runnables import RunnableParallel

# 初始化本地语言模型实例（使用deepseek-r1 7B参数版本）
model = ChatOllama(model="deepseek-r1:7b")

# 构建笑话生成链（管道操作符|表示数据流传递）：
# 1. 定义提示词模板（包含{topic}变量占位符）
# 2. 连接语言模型（自动将模板输出传递给模型）
joke_chain = ChatPromptTemplate.from_template("讲一句关于{topic}的笑话") | model

# 构建诗歌生成链（相同结构）：
# 1. 定义诗歌提示词模板
# 2. 连接相同语言模型实例
poem_chain = ChatPromptTemplate.from_template("写一首关于{topic}的短诗") | model

# 创建并行执行器（同时运行两个处理链）：
# - joke键对应joke_chain的处理结果
# - poem键对应poem_chain的处理结果
map_chain = RunnableParallel(joke=joke_chain, poem=poem_chain)

# 执行并行调用（传入包含topic参数的字典）：
# 1. 自动拆解参数分别传递给两个链
# 2. 并行执行两个生成任务
# 3. 返回包含两个结果的字典（joke和poem键）
ans = map_chain.invoke({"topic": "西游记"})

# 打印合并后的结果（格式：{"joke": "...", "poem": "..."}）
print(ans)
