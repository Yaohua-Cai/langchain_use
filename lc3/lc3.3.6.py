from langchain.document_loaders import DirectoryLoader, TextLoader  # 导入LangChain文档加载组件
from langchain.text_splitter import RecursiveCharacterTextSplitter  # 导入递归文本分割器
from langchain.llms import Ollama  # 导入Ollama本地模型接口
import os  # 导入操作系统接口模块


class TxtDirectoryProcessor:
    def __init__(self, model_name: str = "deepseek-r1:1.5b"):
        """
        初始化文档处理器
        :param model_name: Ollama模型名称，默认为deepseek-r1:7b
        """
        self.llm = Ollama(
            model=model_name,  # 指定本地模型名称
            temperature=0.3,  # 控制生成结果的随机性
            num_ctx=2048  # 设置上下文窗口大小
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,  # 每个文本块1000字符
            chunk_overlap=200,  # 块间重叠200字符保持上下文
            length_function=len  # 使用Python内置len计算长度
        )

    def load_txt_directory(self, dir_path: str):
        """
        加载指定目录下的所有TXT文件
        :param dir_path: 目标目录路径
        :return: 分割后的文档块列表
        """
        if not os.path.isdir(dir_path):  # 检查目录是否存在
            raise ValueError(f"目录不存在: {dir_path}")

        # 创建目录加载器实例
        loader = DirectoryLoader(
            path=dir_path,  # 目标目录路径
            glob="**/*.txt",  # 仅加载TXT文件
            loader_cls=lambda path: TextLoader(path, encoding='utf-8'),  # 关键修改处
            show_progress=True  # 显示加载进度条
        )

        # 执行文档加载并返回Document对象列表
        documents = loader.load()

        # 对文档进行智能分割
        return self.text_splitter.split_documents(documents)

    def analyze_content(self, text: str):
        """
        使用本地模型分析文本内容
        :param text: 待分析文本
        :return: 模型生成的分析结果
        """
        prompt = f"""请分析以下文本内容：
{text}

生成包含以下内容的中文报告：
1. 核心主题识别
2. 关键信息提取
3. 文本情感倾向分析
4. 内容质量评分（1-5星）"""

        return self.llm(prompt)  # 调用本地模型生成分析结果


if __name__ == "__main__":
    # 使用示例
    processor = TxtDirectoryProcessor()  # 创建处理器实例

    # 加载示例目录（替换为实际路径）
    docs = processor.load_txt_directory("./data")
    print(f"成功加载 {len(docs)} 个文本块")

    # 分析前3个文本块
    for i, doc in enumerate(docs[:3]):
        print(f"\n=== 文本块 {i + 1} ===")
        analysis = processor.analyze_content(doc.page_content)
        print(analysis)