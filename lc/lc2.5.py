from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate


# 1. 初始化模型
def setup_ollama():
    return Ollama(
        model="deepseek-r1:1.5b",  # 你本地的模型名称
        base_url="http://localhost:11434",  # Ollama默认地址
        temperature=0.7
    )


# 2. 创建部分填充模板
def create_template():
    # 基础模板（包含所有可能的变量）
    template = """
[角色]：{role}
[风格]：{style}
[问题]：{question}
[要求]：
- 语言：{language}
- 示例数：{examples}
- 字数：{word_limit}"""

    # 创建模板时预填充部分变量（partial_variables）
    return PromptTemplate(
        template=template,
        input_variables=["question", "word_limit"],  # 需要后续填写的变量
        partial_variables={  # 预先固定的变量
            "role": "AI助手",
            "style": "简明专业",
            "language": "中文",
            "examples": 2
        }
    )


# 3. 使用模板
def main():
    llm = setup_ollama()
    prompt_template = create_template()

    # 场景1：普通使用
    prompt1 = prompt_template.format(
        question="解释量子计算的基本原理",
        word_limit=150
    )
    print("【完整提示词1】\n" + prompt1)
    print("\n【模型响应1】\n" + llm(prompt1))

    # 场景2：动态修改部分预设值
    new_template = prompt_template.partial(examples=3, style="幽默风趣")
    prompt2 = new_template.format(
        question="用比喻解释黑洞",
        word_limit=200
    )
    print("\n【完整提示词2】\n" + prompt2)
    print("\n【模型响应2】\n" + llm(prompt2))


if __name__ == "__main__":
    main()
