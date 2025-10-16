import akshare as ak
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from typing import Optional, Tuple
import warnings

# 忽略警告
warnings.filterwarnings('ignore')


class StockAnalyzer:
    def __init__(self, stock_symbol: str, market: str = "A股", period: str = "6mo"):
        """
        初始化股票分析工具

        :param stock_symbol: 股票代码 (例如: "000001" 或 "AAPL")
        :param market: 市场类型 ("A股", "港股", "美股")
        :param period: 数据期间 (格式: "6mo" - 6个月, "1y" - 1年, "max" - 全部历史)
        """
        self.stock_symbol = stock_symbol
        self.market = market
        self.period = period
        self.data = self._fetch_data()

    def _calculate_date_range(self) -> Tuple[str, str]:
        """根据period参数计算日期范围"""
        end_date = datetime.now()

        if self.period == "1y":
            start_date = end_date - timedelta(days=365)
        elif self.period == "3mo":
            start_date = end_date - timedelta(days=90)
        elif self.period == "max":
            start_date = datetime(2000, 1, 1)  # 足够早的日期
        else:  # 默认6个月
            start_date = end_date - timedelta(days=180)

        return start_date.strftime("%Y%m%d"), end_date.strftime("%Y%m%d")

    def _fetch_data(self) -> pd.DataFrame:
        """从AKShare获取股票数据"""
        start_date, end_date = self._calculate_date_range()

        # 根据市场类型选择不同的数据接口
        if self.market == "A股":
            # A股数据
            df = ak.stock_zh_a_hist(
                symbol=self.stock_symbol,
                period="daily",
                start_date=start_date,
                end_date=end_date,
                adjust="hfq"
            )
            # 重命名列以保持一致性
            df.rename(columns={
                '日期': 'Date',
                '开盘': 'Open',
                '最高': 'High',
                '最低': 'Low',
                '收盘': 'Close',
                '成交量': 'Volume'
            }, inplace=True)

        elif self.market == "港股":
            # 港股数据
            df = ak.stock_hk_hist(
                symbol=self.stock_symbol,
                start_date=start_date,
                end_date=end_date,
                adjust="qfq"
            )
            df.rename(columns={
                '日期': 'Date',
                '开盘': 'Open',
                '最高': 'High',
                '最低': 'Low',
                '收盘': 'Close',
                '成交量': 'Volume'
            }, inplace=True)

        elif self.market == "美股":
            # 美股数据 (AKShare使用代码而非名称)
            df = ak.stock_us_hist(
                symbol=self.stock_symbol,
                start_date=start_date,
                end_date=end_date,
                adjust="qfq"
            )
            df.rename(columns={
                '日期': 'Date',
                '开盘': 'Open',
                '最高': 'High',
                '最低': 'Low',
                '收盘': 'Close',
                '成交量': 'Volume'
            }, inplace=True)

        # 转换日期格式并设为索引
        df['Date'] = pd.to_datetime(df['Date'])
        df.set_index('Date', inplace=True)
        df.sort_index(inplace=True)  # 确保时间升序排列

        return df

    def calculate_sma(self, window: int = 20) -> pd.Series:
        """计算简单移动平均线"""
        return self.data['Close'].rolling(window=window).mean()

    def calculate_ema(self, window: int = 12) -> pd.Series:
        """计算指数移动平均线"""
        return self.data['Close'].ewm(span=window, adjust=False).mean()

    def calculate_rsi(self, window: int = 14) -> pd.Series:
        """计算相对强弱指数"""
        delta = self.data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    def calculate_macd(self) -> Tuple[pd.Series, pd.Series]:
        """计算MACD指标"""
        ema12 = self.calculate_ema(12)
        ema26 = self.calculate_ema(26)
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()
        return macd, signal

    def calculate_bollinger_bands(self, window: int = 20, num_std: int = 2) -> Tuple[pd.Series, pd.Series]:
        """计算布林带"""
        sma = self.calculate_sma(window)
        rolling_std = self.data['Close'].rolling(window=window).std()
        upper_band = sma + (rolling_std * num_std)
        lower_band = sma - (rolling_std * num_std)
        return upper_band, lower_band

    def generate_signals(self) -> pd.DataFrame:
        """生成交易信号"""
        signals = pd.DataFrame(index=self.data.index)
        signals['price'] = self.data['Close']

        # SMA交叉策略
        sma_fast = self.calculate_sma(10)
        sma_slow = self.calculate_sma(30)
        signals['sma_signal'] = np.where(sma_fast > sma_slow, 1, -1)

        # RSI策略
        rsi = self.calculate_rsi()
        signals['rsi_signal'] = np.where(rsi < 30, 1, np.where(rsi > 70, -1, 0))

        # MACD策略
        macd, signal_line = self.calculate_macd()
        signals['macd_signal'] = np.where(macd > signal_line, 1, -1)

        # 布林带策略
        upper_band, lower_band = self.calculate_bollinger_bands()
        signals['bollinger_signal'] = np.where(
            self.data['Close'] < lower_band, 1,
            np.where(self.data['Close'] > upper_band, -1, 0)
        )

        # 综合信号 (加权平均)
        weights = {'sma_signal': 0.3, 'rsi_signal': 0.2, 'macd_signal': 0.3, 'bollinger_signal': 0.2}
        signals['final_signal'] = sum(signals[col] * weight for col, weight in weights.items())

        # 生成交易动作
        signals['action'] = np.where(
            signals['final_signal'] > 0.5, 'BUY',
            np.where(signals['final_signal'] < -0.5, 'SELL', 'HOLD')
        )

        # 添加技术指标值
        signals['SMA_10'] = sma_fast
        signals['SMA_30'] = sma_slow
        signals['RSI'] = rsi
        signals['MACD'] = macd
        signals['MACD_Signal'] = signal_line
        signals['Bollinger_Upper'] = upper_band
        signals['Bollinger_Lower'] = lower_band

        return signals

    def plot_analysis(self, save_path: Optional[str] = None):
        """绘制分析图表"""
        plt.figure(figsize=(15, 12))

        # 价格、SMA和布林带
        plt.subplot(3, 1, 1)
        plt.plot(self.data['Close'], label='Close Price', linewidth=2)
        plt.plot(self.calculate_sma(10), label='SMA 10', alpha=0.75)
        plt.plot(self.calculate_sma(30), label='SMA 30', alpha=0.75)
        upper_band, lower_band = self.calculate_bollinger_bands()
        plt.fill_between(self.data.index, upper_band, lower_band, color='gray', alpha=0.2, label='Bollinger Bands')
        plt.title(f'{self.stock_symbol} ({self.market}) Price Analysis')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)

        # RSI
        plt.subplot(3, 1, 2)
        rsi = self.calculate_rsi()
        plt.plot(rsi, label='RSI', color='purple')
        plt.axhline(30, color='r', linestyle='--', alpha=0.7)
        plt.axhline(70, color='r', linestyle='--', alpha=0.7)
        plt.axhline(50, color='gray', linestyle='--', alpha=0.5)
        plt.title('Relative Strength Index (RSI)')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.ylim(0, 100)

        # MACD
        plt.subplot(3, 1, 3)
        macd, signal = self.calculate_macd()
        plt.plot(macd, label='MACD', color='blue')
        plt.plot(signal, label='Signal Line', color='red')
        plt.bar(macd.index, macd - signal, color=np.where(macd - signal > 0, 'g', 'r'), alpha=0.3, label='Histogram')
        plt.axhline(0, color='black', linestyle='-', alpha=0.3)
        plt.title('Moving Average Convergence Divergence (MACD)')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300)
            print(f"图表已保存至：{save_path}")
        else:
            plt.show()

    def generate_report(self, save_path: Optional[str] = None):
        """生成完整的分析报告"""
        signals = self.generate_signals()
        latest_signal = signals.iloc[-1]

        print("\n" + "=" * 50)
        print(f"股票分析报告: {self.stock_symbol} ({self.market})")
        print(f"报告日期: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print("=" * 50)

        print(f"\n当前价格: {latest_signal['price']:.2f}")
        print(f"综合信号强度: {latest_signal['final_signal']:.2f}")
        print(f"建议操作: {latest_signal['action']}")

        print("\n技术指标状态:")
        print(
            f"- SMA(10): {latest_signal['SMA_10']:.2f} | SMA(30): {latest_signal['SMA_30']:.2f} | {'金叉' if latest_signal['SMA_10'] > latest_signal['SMA_30'] else '死叉'}")
        print(
            f"- RSI: {latest_signal['RSI']:.2f} | {'超卖' if latest_signal['RSI'] < 30 else '超买' if latest_signal['RSI'] > 70 else '正常'}")
        print(
            f"- MACD: {latest_signal['MACD']:.2f} | Signal: {latest_signal['MACD_Signal']:.2f} | {'多头' if latest_signal['MACD'] > latest_signal['MACD_Signal'] else '空头'}")
        print(
            f"- 布林带: 上轨 {latest_signal['Bollinger_Upper']:.2f} | 下轨 {latest_signal['Bollinger_Lower']:.2f} | {'触及下轨' if latest_signal['price'] < latest_signal['Bollinger_Lower'] else '触及上轨' if latest_signal['price'] > latest_signal['Bollinger_Upper'] else '通道内'}")

        print("\n近期信号历史:")
        print(signals.tail(5)[['price', 'final_signal', 'action']])

        if save_path:
            signals.to_csv(save_path)
            print(f"\n完整信号数据已保存至：{save_path}")

        return signals


def main():
    # --- 示例使用 ---

    # 示例1: 分析A股股票 (平安银行)
    print("分析A股股票...")
    analyzer_a = StockAnalyzer(stock_symbol="000001", market="A股", period="1y")
    report_a = analyzer_a.generate_report("平安银行_分析报告.csv")
    analyzer_a.plot_analysis("平安银行_技术分析.png")

    analyzer_b = StockAnalyzer(stock_symbol="002157", market="A股", period="1y")
    report_b = analyzer_b.generate_report("正邦科技_分析报告.csv")
    analyzer_b.plot_analysis("正邦科技_技术分析.png")

    analyzer_c = StockAnalyzer(stock_symbol="600702", market="A股", period="1y")
    report_c = analyzer_c.generate_report("舍得酒业_分析报告.csv")
    analyzer_c.plot_analysis("舍得酒业_技术分析.png")

    # 示例2: 分析港股股票 (腾讯控股)
    print("\n分析港股股票...")
    analyzer_hk = StockAnalyzer(stock_symbol="00700", market="港股", period="6mo")
    report_hk = analyzer_hk.generate_report("腾讯控股_分析报告.csv")
    analyzer_hk.plot_analysis("腾讯控股_技术分析.png")


if __name__ == "__main__":
    main()
