from langchain_community.llms import Ollama
from langchain.prompts import PipelinePromptTemplate, PromptTemplate


def setup_ollama():
    """初始化Ollama本地模型连接"""
    return Ollama(
        model="deepseek-r1:1.5b",
        base_url="http://localhost:11434",
        temperature=0.7,
        top_k=50
    )


def build_pipeline_template():
    """构建多阶段提示词管道"""
    # 第一阶段：定义系统角色
    system_template = """你是一个专业的{domain}专家，擅长用{style}风格回答问题"""
    system_prompt = PromptTemplate(
        template=system_template,
        input_variables=["domain", "style"]
    )

    # 第二阶段：定义任务指令
    task_template = """\n\n请根据以下要求处理任务：
任务类型：{task_type}
详细要求：{requirements}"""
    task_prompt = PromptTemplate(
        template=task_template,
        input_variables=["task_type", "requirements"]
    )

    # 第三阶段：定义具体问题
    question_template = """\n\n问题内容：{question}
附加说明：{notes}"""
    question_prompt = PromptTemplate(
        template=question_template,
        input_variables=["question", "notes"]
    )

    # 组合成管道提示
    return PipelinePromptTemplate(
        final_prompt=PromptTemplate(
            template="{system_info}{task_info}{question_content}",
            input_variables=[]
        ),
        pipeline_prompts=[
            ("system_info", system_prompt),
            ("task_info", task_prompt),
            ("question_content", question_prompt)
        ]
    )


def run_demo():
    llm = setup_ollama()
    pipeline_template = build_pipeline_template()

    # 填充管道参数
    full_prompt = pipeline_template.format(
        domain="人工智能",
        style="简明易懂",
        task_type="概念解释",
        requirements="用比喻说明技术原理",
        question="什么是神经网络？",
        notes="面向初学者解释"
    )

    print("生成的完整提示词：\n", full_prompt)
    print("\n模型响应：\n", llm(full_prompt))


if __name__ == "__main__":
    run_demo()
