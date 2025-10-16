# 从langchain_core.prompts模块导入PromptTemplate类
# 用于创建基础提示模板，处理单轮输入输出映射
from langchain_core.prompts import PromptTemplate

# 从langchain_core.prompts模块导入FewShotPromptTemplate类
# 用于创建包含示例的少样本提示模板
from langchain_core.prompts import FewShotPromptTemplate

# 从langchain.prompts.example_selector模块导入LengthBasedExampleSelector类
# 用于根据文本长度动态选择示例
from langchain.prompts.example_selector import LengthBasedExampleSelector

# 定义示例数据集，包含5组反义词对
# 每个示例是字典格式，包含input(原词)和output(反义词)
examples = [
    {"input": "happy", "output": "sad"},
    {"input": "tall", "output": "short"},
    {"input": "energetic", "output": "lethargic"},
    {"input": "sunny", "output": "gloomy"},
    {"input": "windy", "output": "calm"},
]

# 创建示例提示模板，定义单个示例的展示格式
# input_variables指定模板需要两个变量：input和output
# template定义示例的展示结构：Input: {input}\nOutput: {output}
example_prompt = PromptTemplate(
    input_variables=["input", "output"],
    template="Input: {input}\nOutput: {output}",
)

# 创建基于长度的示例选择器
# examples参数传入示例数据集
# example_prompt参数指定如何格式化每个示例
# max_length=25设置示例部分的最大总长度(字符数)
example_selector = LengthBasedExampleSelector(
    examples=examples,
    example_prompt=example_prompt,
    max_length=25
)

# 创建动态少样本提示模板
# example_selector参数指定使用前面创建的基于长度的选择器
# example_prompt参数指定示例格式化方式
# prefix参数设置提示前缀文本(所有示例之前显示的内容)
# suffix参数设置提示后缀文本(所有示例之后显示的内容)
# input_variables指定最终模板需要的外部变量(此处只需要adjective)
dynamic_prompt = FewShotPromptTemplate(
    example_selector=example_selector,
    example_prompt=example_prompt,
    prefix="Give the antonym of every input",
    suffix="Input: {adjective}\nOutput:\n\n",
    input_variables=["adjective"],
)

# 测试短输入场景(会显示更多示例)
# 格式化提示模板，传入adjective="big"
# 由于输入很短，选择器会尽可能多地包含示例
print(dynamic_prompt.format(adjective="big"))

# 测试长输入场景(会减少示例数量)
# 创建超长输入字符串模拟长输入情况
long_string = "big and huge and massive and large and gigantic and tall and much much much much much bigger than everything else"
# 格式化提示模板，传入长字符串
# 由于输入很长，选择器会自动减少示例数量以保证总长度不超过限制
print(dynamic_prompt.format(adjective=long_string))