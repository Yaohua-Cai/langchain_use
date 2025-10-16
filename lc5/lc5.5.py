# 导入必要的库
from langchain_community.llms import Ollama  # 用于加载本地Ollama模型
from langchain.callbacks.base import BaseCallbackHandler  # 回调处理器基类


# 自定义回调处理器类，继承自BaseCallbackHandler
class MyCustomCallbackHandler(BaseCallbackHandler):
    def on_llm_start(self, serialized, prompts, **kwargs):
        """当LLM开始处理时触发"""
        print("\n--- LLM开始处理 ---")
        print(f"输入提示词: {prompts}")  # 打印输入的提示词

    def on_llm_new_token(self, token: str, **kwargs):
        """当生成新token时触发"""
        print(f"生成Token: {token}", end="", flush=True)  # 实时打印生成的token

    def on_llm_end(self, response, **kwargs):
        """当LLM完成处理时触发"""
        print("\n--- LLM处理完成 ---")
        print(f"完整响应: {response}")  # 打印完整响应

    def on_llm_error(self, error, **kwargs):
        """当LLM处理出错时触发"""
        print(f"\n--- 发生错误 ---\n{error}")  # 打印错误信息


# 主函数
def main():
    # 初始化Ollama模型，指定本地模型名称
    llm = Ollama(
        model="deepseek-r1:7b",  # 使用deepseek-r1:7b模型
        temperature=0.7,  # 控制生成随机性的参数
        callbacks=[MyCustomCallbackHandler()]  # 传入自定义回调处理器
    )

    # 定义提示词
    prompt = "请解释CNN的基本原理"

    print("=== 开始对话 ===")
    # 调用模型生成响应
    response = llm(prompt)
    print("\n=== 对话结束 ===")


# 程序入口
if __name__ == "__main__":
    main()
