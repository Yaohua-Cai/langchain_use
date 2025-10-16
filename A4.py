import akshare as ak
from datetime import datetime
from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from typing import Dict, Any
import pandas as pd
from langchain_core.callbacks import StreamingStdOutCallbackHandler


class StockAdvisor:
    def __init__(self, api_key: str):
        self.llm = ChatOpenAI(
            model="glm-4.5",
            temperature=0.7,
            streaming=True,
            callbacks=[StreamingStdOutCallbackHandler()],
            openai_api_key=api_key,
            openai_api_base="https://open.bigmodel.cn/api/paas/v4/"
        )

    def get_stock_data(self, stock_code: str) -> pd.DataFrame:
        """获取A股历史数据"""
        end_date = datetime.now().strftime("%Y%m%d")
        return ak.stock_zh_a_hist(
            symbol=stock_code,
            period="daily",
            start_date="20250601",
            end_date=end_date
        )

    def analyze_technical(self, data: pd.DataFrame) -> Dict[str, Any]:
        """计算技术指标"""
        latest = data.iloc[-1]
        return {
            "current_price": latest["收盘"],
            "ma10": data["收盘"].tail(10).mean(),
            "ma30": data["收盘"].tail(30).mean(),
            "high_20": data["最高"].tail(20).max(),
            "low_20": data["最低"].tail(20).min(),
            "volume_avg": data["成交量"].tail(5).mean()
        }

    def generate_advice(self, stock_code: str, tech_data: Dict[str, Any]) -> str:
        """生成投资建议"""
        prompt = ChatPromptTemplate.from_template("""
        作为专业股票分析师，请基于以下{stock_code}的技术数据提供投资建议:

        当前价格: {current_price:.2f}
        10日均线: {ma10:.2f}
        30日均线: {ma30:.2f}
        20日最高: {high_20:.2f}
        20日最低: {low_20:.2f}
        5日平均成交量: {volume_avg:.2f}

        请给出包含以下内容的建议:
        1. 短期(1周)操作建议
        2. 中期(1-3月)展望
        3. 关键支撑/阻力位
        4. 风险提示
        5. 具体买卖点位建议
        """)

        chain = prompt | self.llm | StrOutputParser()
        return chain.invoke({
            "stock_code": stock_code,
            **tech_data
        })

    def analyze_stock(self, stock_code: str) -> Dict[str, Any]:
        """分析股票并返回完整结果"""
        data = self.get_stock_data(stock_code)
        tech_data = self.analyze_technical(data)
        advice = self.generate_advice(stock_code, tech_data)

        return {
            "stock_code": stock_code,
            "analysis_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "technical_data": tech_data,
            "advice": advice,
            "signals": data.tail(5).to_dict("records")
        }


if __name__ == "__main__":
    # 使用示例
    advisor = StockAdvisor(api_key="d90cfa3a4eb44f06a84cee2633b8e0d0.k0PZlZEbz3InOqPd")
    result = advisor.analyze_stock("600519")  # 平安银行
    print("\n投资建议:\n", result["advice"])
