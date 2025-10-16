import json
from typing import Dict, List, Optional, Tuple


class ReActAgent:
    """ReAct智能体核心类，结合推理和行动"""

    def __init__(self, tools: Dict[str, callable]):
        # 初始化工具集，格式为 {"工具名": 可调用函数}
        self.tools = tools
        # 存储思考过程的列表
        self.thoughts = []
        # 存储观察结果的列表
        self.observations = []

    def run(self, query: str, max_steps: int = 5) -> str:
        """
        执行ReAct循环的主方法
        :param query: 用户输入的问题
        :param max_steps: 最大迭代次数防止无限循环
        :return: 最终答案
        """
        # 初始思考：理解用户问题
        thought = f"用户询问: {query}"
        self.thoughts.append(thought)

        for step in range(max_steps):
            # 1. 思考阶段：决定下一步行动
            action = self._think(query)

            # 如果没有行动则终止循环
            if action is None:
                break

            # 2. 行动阶段：执行工具调用
            observation = self._act(action)

            # 3. 观察阶段：记录工具返回结果
            self._observe(observation)

            # 检查是否已获得最终答案
            if self._is_answer(observation):
                return observation

        # 返回最终结论或失败信息
        return self._conclude()

    def _think(self, query: str) -> Optional[Dict]:
        """
        推理阶段：决定下一步要执行的动作
        :return: 动作字典或None(当认为可以回答时)
        """
        # 模拟LLM的思考过程（实际应用应替换为真实模型）
        if "天气" in query:
            return {"action": "weather", "args": {"location": "北京"}}
        elif "计算" in query:
            return {"action": "calculator", "args": {"expression": "3+5*2"}}
        else:
            return None  # 表示可以直接回答

    def _act(self, action: Dict) -> str:
        """
        执行动作：调用对应的工具函数
        :param action: 包含工具名和参数的字典
        :return: 工具执行结果
        """
        tool_name = action["action"]
        args = action["args"]

        # 检查工具是否存在
        if tool_name not in self.tools:
            return f"错误：未找到工具 {tool_name}"

        try:
            # 调用工具并返回结果
            result = self.tools[tool_name](**args)
            return str(result)
        except Exception as e:
            return f"工具执行错误: {str(e)}"

    def _observe(self, observation: str):
        """记录观察结果到历史"""
        self.observations.append(observation)

    def _is_answer(self, observation: str) -> bool:
        """判断当前观察是否是最终答案"""
        return not any(err in observation.lower()
                       for err in ["错误", "未找到", "无效"])

    def _conclude(self) -> str:
        """生成最终结论"""
        if not self.observations:
            return "无法回答该问题"

        # 返回最后一次有效观察
        return self.observations[-1]

    # 工具函数定义


def weather_tool(location: str) -> str:
    """模拟天气查询工具"""
    # 实际应用应调用真实API
    return f"{location}的天气：晴，25℃"


def calculator_tool(expression: str) -> float:
    """模拟计算器工具"""
    return eval(expression)  # 注意：实际项目应使用更安全的计算方式


if __name__ == "__main__":
    # 1. 准备工具集
    tools = {
        "weather": weather_tool,
        "calculator": calculator_tool
    }

    # 2. 创建ReAct智能体
    agent = ReActAgent(tools)

    # 3. 运行示例查询
    queries = [
        "北京今天天气怎么样？",
        "请计算3+5*2的值"
    ]

    for query in queries:
        print(f"\n问题: {query}")
        result = agent.run(query)
        print(f"回答: {result}")
        print("思考过程:", agent.thoughts)
        agent.thoughts = []  # 重置思考记录
