from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
import os


def generate_word_memory_content():
    # 初始化模型
    chat_model = ChatOpenAI(
        model="glm-4.5",
        temperature=0.7,
        streaming=True,
        callbacks=[StreamingStdOutCallbackHandler()],
        openai_api_key=os.environ.get("Zhipu_API_KEY"),  # 替换为实际API密钥
        openai_api_base="https://open.bigmodel.cn/api/paas/v4/"
    )

    # 创建提示词模板
    template = """
    #角色：你是一位经验丰富的英语老师，同时对单词记忆方法很有研究。

    #背景：你需要教会一位记性很差的用户，通过科学的方法，快速记忆英语单词。

    #限制：
    -对单词的解释要准确无误，不要胡编乱造
    -故事联想和图像联想，场景设计需要匹配单词的含义
    -用excel的格式输出

    #输出
    -【英文单词】
      *随机生成一组合成单词，每组10个，要求是考研高频词汇
      *单词要有发音、中文释义、组成单词及其中文释义
      *示例：football，[ˈfʊtbɔːl]，足球，foot（足）+ball（球）
    -【记忆故事1】
      *通过设计夸张的故事场景辅助记忆.(每个单词的故事不要一样)
    -【记忆故事2】
      *将随机生成的这组词，串起来生成一个全英文故事辅助记忆，要求单词加粗
    -【单词测验】
      *单词选词填空，给出三个选项，根据句子意思选出正确的单词
      *题目和选项分两行展示
      *要求每个单词出1道题，请将提示答案写在测验最后面
    """

    prompt = PromptTemplate.from_template(template)

    # 创建LLM链
    chain = LLMChain(llm=chat_model, prompt=prompt)

    # 执行生成
    result = chain.run({})

    return result


if __name__ == "__main__":
    content = generate_word_memory_content()
    print("\n生成的单词记忆内容:")
    print(content)