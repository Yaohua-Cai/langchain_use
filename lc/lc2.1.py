
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate

# 初始化Ollama模型
llm = Ollama(
    model="deepseek-r1:1.5b",
    base_url="http://localhost:11434",
    temperature=0.7
)

# 示例1：f-string格式模板
fstring_template = PromptTemplate.from_template(
    """你是一个专业{role}，请用{style}风格回答以下问题：
问题：{question}
回答：""",
    template_format="f-string"
)

# 示例2：jinja2格式模板
jinja2_template = PromptTemplate.from_template(
    """{% for item in items %}
- {{ item }}
{% endfor %}
请总结上述内容的共同点：""",
    template_format="jinja2"
)

def run_prompt_examples():
    # 使用f-string模板
    fstring_prompt = fstring_template.format(
        role="AI研究员",
        style="学术论文",
        question="解释Transformer架构的核心创新"
    )
    print("f-string模板生成的提示词：\n", fstring_prompt)
    print("模型响应：", llm(fstring_prompt))

    # 使用jinja2模板
    jinja2_prompt = jinja2_template.format(
        items=["机器学习", "深度学习", "强化学习"]
    )
    print("\njinja2模板生成的提示词：\n", jinja2_prompt)
    print("模型响应：", llm(jinja2_prompt))

if __name__ == "__main__":
    run_prompt_examples()
