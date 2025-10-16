from langchain_community.chat_models import ChatOpenAI
from langchain_community.llms import Ollama
from langchain_core.callbacks import StreamingStdOutCallbackHandler
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import List, Dict
import json


class TreeOfThought:
    def __init__(self):
        # self.llm = Ollama(model="deepseek-r1:7b", temperature=0.7)
        self.llm =  ChatOpenAI(
            model="glm-4.5",  # 指定使用GLM-4.5模型
            temperature=0.7,  # 控制生成随机性(0-1,越大越有创意)
            streaming=True,  # 启用流式输出模式
            callbacks=[StreamingStdOutCallbackHandler()],  # 添加标准输出回调
            openai_api_key="d90cfa3a4eb44f06a84cee2633b8e0d0.k0PZlZEbz3InOqPd",  # 替换为实际API密钥
            openai_api_base="https://open.bigmodel.cn/api/paas/v4/"  # GLM专用API端点
        )
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个善于多角度思考的AI助手。请生成多个可能的解决方案分支。"),
            ("human", "{question}")
        ])
        self.chain = self.prompt | self.llm | StrOutputParser()

    def generate_branches(self, question: str, branch_count: int = 3) -> List[str]:
        """生成初始思维分支"""
        modified_prompt = f"{question}\n请提供{branch_count}种不同的解决思路："
        response = self.chain.invoke({"question": modified_prompt})
        return [branch.strip() for branch in response.split("\n") if branch.strip()]

    def evaluate_branch(self, branch: str) -> Dict:
        """评估单个思维分支"""
        eval_prompt = f"评估以下解决方案的可行性：\n{branch}\n请给出评分(1-10)和改进建议"
        evaluation = self.chain.invoke({"question": eval_prompt})
        return {"branch": branch, "evaluation": evaluation}

    def synthesize_solution(self, evaluations: List[Dict]) -> str:
        """综合最优解决方案"""
        synth_prompt = "综合以下评估结果给出最终方案：\n" + \
                       "\n".join([f"{idx + 1}. {e['branch']}\n评估：{e['evaluation']}"
                                  for idx, e in enumerate(evaluations)])
        return self.chain.invoke({"question": synth_prompt})


def main():
    tot = TreeOfThought()
    question = "如何提高电商网站的转化率？"

    print("生成思维树分支...")
    branches = tot.generate_branches(question)
    print("\n".join([f"分支{i + 1}: {b}" for i, b in enumerate(branches)]))

    print("\n评估各分支...")
    evaluations = [tot.evaluate_branch(b) for b in branches]
    for eval in evaluations:
        print(f"\n分支内容：{eval['branch']}\n评估结果：{eval['evaluation']}")

    print("\n生成最终方案...")
    final_solution = tot.synthesize_solution(evaluations)
    print(f"\n最优方案：\n{final_solution}")


if __name__ == "__main__":
    main()
