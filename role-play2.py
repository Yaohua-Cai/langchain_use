# 从langchain_core.prompts模块导入ChatPromptTemplate类
# 这个类用于创建和管理对话式提示模板
from langchain_core.prompts import ChatPromptTemplate

# 从langchain_community.chat_models模块导入ChatOllama类
# 这个类提供了与Ollama语言模型交互的接口
from langchain_community.chat_models import ChatOllama

# 使用ChatPromptTemplate的from_template方法创建一个提示模板
# 模板内容是一个要求生成300字以内中文故事的指令，{topic}是占位符
prompt = ChatPromptTemplate.from_template("请编写一篇关于{topic}的中文小故事，不超过300字")

# 创建ChatOllama模型实例
# 指定使用的模型为"deepseek-r1:7b"(7B参数的深度求索模型)
model = ChatOllama(model="deepseek-r1:7b")

# 使用管道操作符(|)将提示模板和模型连接成处理链
# 这种语法表示数据将先通过提示模板处理，再传递给模型
chain = prompt | model

# 调用处理链并传入参数
# invoke方法执行链式处理，输入是一个字典，指定topic为"西游记"
x = chain.invoke({"topic": "西游记"})

# 打印模型生成的故事结果
print(x)