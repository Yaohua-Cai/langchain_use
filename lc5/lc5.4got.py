from langchain_community.chat_models import ChatOpenAI
from langchain_community.llms import Ollama
from langchain_core.callbacks import StreamingStdOutCallbackHandler
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import Dict, List
import networkx as nx
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Heiti TC']  # 设置黑体显示中文
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示异常



class GraphOfThought:
    def __init__(self):
        self.llm = Ollama(model="deepseek-r1:1.5b", temperature=0.8)
        # self.llm = ChatOpenAI(
        #     model="glm-4.5",  # 指定使用GLM-4.5模型
        #     temperature=0.7,  # 控制生成随机性(0-1,越大越有创意)
        #     streaming=True,  # 启用流式输出模式
        #     callbacks=[StreamingStdOutCallbackHandler()],  # 添加标准输出回调
        #     openai_api_key="d90cfa3a4eb44f06a84cee2633b8e0d0.k0PZlZEbz3InOqPd",  # 替换为实际API密钥
        #     openai_api_base="https://open.bigmodel.cn/api/paas/v4/"  # GLM专用API端点
        # )
        self.graph = nx.DiGraph()
        self.node_counter = 0

    def generate_initial_nodes(self, question: str, node_count: int = 3) -> List[int]:
        """生成初始思维节点"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个多维度思考的AI助手。请为问题生成多个思考角度。"),
            ("human", f"{question}\n请提供{node_count}个不同的思考出发点：")
        ])
        chain = prompt | self.llm | StrOutputParser()
        responses = chain.invoke({"question": question})

        node_ids = []
        for idx, thought in enumerate(responses.split("\n")[:node_count]):
            node_id = self._add_node(f"初始观点_{idx}", thought.strip())
            node_ids.append(node_id)
        return node_ids

    def expand_node(self, node_id: int, depth: int = 2) -> None:
        """递归扩展思维节点"""
        if depth <= 0:
            return

        node_data = self.graph.nodes[node_id]
        prompt = ChatPromptTemplate.from_messages([
            ("system", "基于以下思考点，请生成3个相关的深化思考方向："),
            ("human", f"当前思考：{node_data['content']}\n请生成后续思考：")
        ])
        chain = prompt | self.llm | StrOutputParser()
        responses = chain.invoke({"question": ""})

        for thought in responses.split("\n")[:3]:
            if thought.strip():
                new_id = self._add_node(f"深化_{depth}", thought.strip())
                self.graph.add_edge(node_id, new_id)
                self.expand_node(new_id, depth - 1)

    def _add_node(self, label: str, content: str) -> int:
        """添加节点到思维图"""
        self.node_counter += 1
        self.graph.add_node(self.node_counter,
                            label=label,
                            content=content,
                            depth=len(label.split("_")))
        return self.node_counter

    def visualize(self):
        """可视化思维图"""
        pos = nx.spring_layout(self.graph)
        plt.figure(figsize=(12, 8))

        node_colors = [n[1]['depth'] for n in self.graph.nodes(data=True)]
        labels = {n[0]: f"{n[1]['label']}\n{n[1]['content'][:30]}..."
                  for n in self.graph.nodes(data=True)}

        nx.draw(self.graph, pos,
                node_color=node_colors,
                cmap=plt.cm.Blues,
                with_labels=True,
                labels=labels,
                font_size=8,
                node_size=2000,
                alpha=0.8)
        plt.title("思维图(Graph of Thought)")
        plt.show()

    def synthesize(self) -> str:
        """综合思维图生成最终结论"""
        leaf_nodes = [n for n in self.graph.nodes()
                      if self.graph.out_degree(n) == 0]

        prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个思维整合专家。请综合以下思考路径得出结论："),
            ("human", "\n".join(
                f"路径 {i + 1}: {self._get_path_content(n)}"
                for i, n in enumerate(leaf_nodes)
            ))
        ])
        chain = prompt | self.llm | StrOutputParser()
        return chain.invoke({"question": ""})

    def _get_path_content(self, node_id: int) -> str:
        """获取从根节点到指定节点的路径内容"""
        path = []
        while True:
            node = self.graph.nodes[node_id]
            path.append(node['content'])
            predecessors = list(self.graph.predecessors(node_id))
            if not predecessors:
                break
            node_id = predecessors[0]
        return " → ".join(reversed(path))


def main():
    got = GraphOfThought()
    question = "如何提高远程团队的工作效率？"

    # 生成初始思维节点
    root_ids = got.generate_initial_nodes(question)

    # 扩展思维图
    for node_id in root_ids:
        got.expand_node(node_id)

    # 可视化思维图
    got.visualize()

    # 生成最终结论
    conclusion = got.synthesize()
    print("\n综合结论：")
    print(conclusion)


if __name__ == "__main__":
    main()
