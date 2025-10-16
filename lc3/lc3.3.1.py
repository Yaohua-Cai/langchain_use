
# 导入所需库
from langchain.document_loaders import CSVLoader  # LangChain的CSV加载器
from langchain.llms import Ollama  # Ollama本地模型接口
from langchain.chains import LLMChain  # 创建LLM链式调用
from langchain.prompts import PromptTemplate  # 提示词模板

# 初始化CSV加载器
loader = CSVLoader(
    file_path="data/31.csv",  # CSV文件路径（请替换为实际文件）
    encoding="utf-8",  # 文件编码格式
    csv_args={
        "delimiter": ",",  # 指定分隔符为逗号
        "quotechar": '"',  # 指定引用符为双引号
    },
)

# 加载CSV文档数据
documents = loader.load()  # 返回Document对象列表，每个Document包含页面内容和元数据

# 初始化Ollama本地模型
llm = Ollama(
    model="deepseek-r1:1.5b",  # 指定使用的模型名称
    temperature=0.7,  # 控制生成结果的随机性（0-1）
    base_url="http://localhost:11434",  # Ollama服务地址（默认本地）
)

# 创建提示词模板
prompt_template = """
请分析以下CSV数据并总结关键信息：
{text}

请用中文回答，按以下格式输出：
1. 数据概况：记录数量、字段数量
2. 关键字段分析：最重要的3个字段及其特征
3. 数据质量评估：缺失值、异常值情况
"""

prompt = PromptTemplate(
    template=prompt_template,  # 定义模板内容
    input_variables=["text"],  # 声明模板变量
)

# 创建LLM处理链
analysis_chain = LLMChain(
    llm=llm,  # 绑定本地模型
    prompt=prompt,  # 绑定提示词模板
    verbose=True,  # 显示详细运行日志
)

# 提取CSV文本内容（取前5条记录作为示例）
sample_text = "\n".join([doc.page_content for doc in documents[:5]])

# 执行分析任务
result = analysis_chain.run(text=sample_text)

# 打印分析结果
print("="*50 + "\nCSV分析报告：")
print(result)
print("="*50)

if __name__ == "__main__":
    print("CSV分析任务已启动...")
