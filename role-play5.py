# 从typing模块导入List类型，用于类型注解
from typing import List

# 从langchain_core.prompts导入PromptTemplate类，用于创建提示模板
from langchain_core.prompts import PromptTemplate

# 从langchain_community.llms.ollama导入Ollama类，用于与Ollama模型交互
from langchain_community.llms.ollama import Ollama

# 从langchain.output_parsers导入PydanticOutputParser类，用于解析模型输出
from langchain.output_parsers import PydanticOutputParser

# 从langchain.pydantic_v1导入BaseModel和Field，用于定义数据模型
from langchain.pydantic_v1 import BaseModel, Field

# 从pydantic导入BaseModel，用于数据验证(虽然与上面重复，但实际代码中应保留一个)
from pydantic import BaseModel

# 定义Actor数据模型，继承自BaseModel
class Actor(BaseModel):
    # 定义name字段，类型为str，描述为"作者姓名"
    name: str = Field(description="name of an author")
    # 定义book_names字段，类型为字符串列表，描述为"所写书籍名称列表"
    book_names: List[str] = Field(description="list of names of book they wrote")

# 定义查询字符串，要求随机生成中国作家及其作品
actor_query = "随机生成一位知名的中国作家及其代表作品"

# 创建PydanticOutputParser实例，指定解析目标为Actor模型
parser = PydanticOutputParser(pydantic_object=Actor)

# 创建PromptTemplate实例，构建提示模板
prompt = PromptTemplate(
    # 模板内容包含问题占位符{query}和格式指令占位符{format_instructions}
    template="请回答下面的问题：\n{query}\n\n{format_instructions}\n如果输出是代码块，请不要包含首尾的```符号",
    # 指定输入变量为query
    input_variables=["query"],
    # 部分变量format_instructions从parser获取格式指令
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

# 格式化提示模板，传入查询内容
input = prompt.format_prompt(query=actor_query)
# 打印格式化后的提示内容
print(input)

# 创建Ollama模型实例，指定使用deepseek-r1:1.5b模型
model = Ollama(model="deepseek-r1:7b")
# 调用模型生成输出，将提示转换为字符串传入
output = model(input.to_string())
# 打印模型原始输出
print(output)

# 使用parser解析模型输出，转换为Actor对象
parsed_result = parser.parse(output)

print(parsed_result)