# 导入必要模块
from langchain.chains import TransformChain  # Transform Chain核心类
from langchain_community.llms import Ollama  # Ollama本地模型接口
from langchain_core.prompts import PromptTemplate  # 提示词模板
from langchain.chains import LLMChain  # 基础链
from typing import Dict, Any  # 类型注解

# 1. 初始化本地Ollama模型（确保已运行ollama pull deepseek-r1:7b）
llm = Ollama(
    model="deepseek-r1:1.5b",  # 指定模型名称
    temperature=0.3,  # 控制生成随机性（0-1）
    stop=["\n"]  # 停止生成标记
)


# 2. 定义转换函数（Transform Chain的核心）
def transform_func(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """
    自定义转换逻辑：
    - 接收字典输入
    - 对输入文本进行预处理
    - 返回处理后的字典
    """
    # 获取原始输入文本
    original_text = inputs["text"]

    # 示例转换：将文本转为大写并添加前缀
    transformed_text = f"转换后文本：{original_text.upper()}"

    # 返回处理结果（必须保持字典格式）
    return {"transformed_text": transformed_text}


# 3. 创建Transform Chain
transform_chain = TransformChain(
    input_variables=["text"],  # 声明输入变量名
    output_variables=["transformed_text"],  # 声明输出变量名
    transform=transform_func,  # 绑定转换函数
    verbose=True  # 显示处理过程（调试用）
)

# 4. 创建后续LLM链（演示链式调用）
prompt_template = PromptTemplate(
    input_variables=["transformed_text"],  # 接收转换后的文本
    template="请分析以下文本：{transformed_text}"  # 提示词模板
)
llm_chain = LLMChain(llm=llm, prompt=prompt_template)

# 5. 组合链（Transform Chain + LLM Chain）
final_chain = transform_chain | llm_chain  # 使用管道符组合


# 6. 测试函数
def process_text(text):
    """执行完整处理流程"""
    print(f"原始输入：{text}")

    # 单独测试Transform Chain
    transformed = transform_chain.invoke({"text": text})
    print(f"转换阶段：{transformed['transformed_text']}")

    # 测试完整链
    result = final_chain.invoke({"text": text})
    print(f"最终输出：{result['text']}\n{'=' * 50}")


# 7. 演示不同输入
if __name__ == "__main__":
    process_text("hello world")  # 测试英文
    process_text("你好，世界")  # 测试中文
    process_text("12345")  # 测试数字
