from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate


def initialize_ollama():
    """初始化Ollama本地模型连接"""
    return Ollama(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434",
        temperature=0.7,
        top_k=40
    )


def create_partial_prompt():
    """创建带partial_variables的PromptTemplate"""
    # 定义基础模板结构
    template = """作为{role}，请用{style}风格回答：
{user_input}

附加要求：
- 使用{language}语言
- 包含{detail_level}细节
- 限制在{word_count}字内"""

    # 设置固定变量（partial_variables）
    fixed_vars = {
        "role": "AI助手",
        "style": "简明易懂",
        "language": "中文",
        "detail_level": "技术细节",
        "word_count": "200"
    }

    # 创建PromptTemplate实例
    prompt = PromptTemplate(
        template=template,
        input_variables=["user_input"],  # 动态输入变量
        partial_variables=fixed_vars,  # 固定变量
        template_format="f-string",
        validate_template=True
    )
    return prompt


def run_example():
    """运行示例演示"""
    llm = initialize_ollama()
    prompt_template = create_partial_prompt()

    # 示例1：直接使用模板
    formatted_prompt = prompt_template.format(
        user_input="解释神经网络的基本原理"
    )
    print("生成的提示词：\n", formatted_prompt)
    print("\n模型响应：", llm(formatted_prompt))

    # 示例2：修改部分变量
    new_partial = prompt_template.partial(word_count="100")
    short_prompt = new_partial.format(
        user_input="用一句话说明AI是什么"
    )
    print("\n修改后的提示词：\n", short_prompt)
    print("\n简短响应：", llm(short_prompt))


if __name__ == "__main__":
    run_example()
