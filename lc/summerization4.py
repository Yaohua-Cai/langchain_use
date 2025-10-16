# 导入递归文本分割器（按字符递归分割保持语义完整性）
from langchain.text_splitter import RecursiveCharacterTextSplitter

# 创建文本分割器实例（每个分块最大10字符，重叠5字符）
text_splitter = RecursiveCharacterTextSplitter(chunk_size=10, chunk_overlap=5)
# 测试中文文本分割（注意：实际应按语义分割，此处演示用）
print(text_splitter.split_text("你好,南京市长江大桥"))  # 输出：['你好,南京市', '南京市长江大', '长江大桥']
print(text_splitter.split_text("你好,南京市长江大桥"))  # 重复测试

# 导入字典键值提取工具
from operator import itemgetter
# 导入LangChain可运行接口
from langchain_core.runnables import RunnableLambda
# 导入聊天提示词模板
from langchain_core.prompts import ChatPromptTemplate
# 导入Ollama本地模型接口
from langchain_community.chat_models import ChatOllama

# 定义单参数函数
def length_function(text):
    """计算文本长度"""
    return len(text)  # 返回字符串字符数

# 定义多参数函数
def _multiple_length_function(text1, text2):
    """计算两文本长度乘积"""
    return len(text1) * len(text2)  # 返回长度乘积

# 将多参数函数改造为单参数版本（接收字典输入）
def multiple_length_function(_dict):
    """适配器函数：从字典提取参数"""
    return _multiple_length_function(_dict["text1"], _dict["text2"])

# 创建聊天提示词模板（包含{a}和{b}两个变量）
prompt = ChatPromptTemplate.from_template(" {a} + {b} 是多少？")
# 初始化本地语言模型（使用deepseek-r1 7B版本）
model = ChatOllama(model="deepseek-r1:1.5b")

# 构建基础链（直接组合提示词和模型）
chain1 = prompt | model  # 简单管道操作符组合

# 构建复杂处理链（演示数据流操作）
chain = (
    {
        # 路径a：提取foo字段 -> 计算长度
        "a": itemgetter("foo") | RunnableLambda(length_function),
        # 路径b：构造含text1/text2的字典 -> 计算长度乘积
        "b": {
            "text1": itemgetter("foo"),  # 提取foo字段
            "text2": itemgetter("bar")   # 提取bar字段
        } | RunnableLambda(multiple_length_function)
    }
    | prompt  # 将处理结果注入提示词
    | model   # 发送给语言模型
)

# 执行链式调用（输入测试字典）
k = chain.invoke({
    "foo": "bar",  # 长度3
    "bar": "gah"   # 长度3
})
# 打印模型响应（预期问题：what is 3 + 9）
print(k)
