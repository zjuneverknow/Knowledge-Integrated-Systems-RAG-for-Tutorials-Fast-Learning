import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def plot_latency_distribution(file_path: str = "data/dataset/eval_time.json"):
    """
    读取指定路径的 JSON 文件，提取延迟数据，并绘制延迟分布直方图。

    Args:
        file_path: 包含 RAG 评估结果的 JSON 文件路径。
    """
    try:
        # 1. 读取 JSON 文件
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if not data:
            print("错误: JSON 文件内容为空。")
            return

        # 2. 转换为 DataFrame 并提取延迟数据
        df = pd.DataFrame(data)

        if 'latency' not in df.columns:
            print("错误: 数据中未找到 'latency' 字段。请确认 JSON 结构中包含该键。")
            return

        latencies = df['latency']

        # 3. 计算关键统计指标
        avg_latency = latencies.mean()
        p95_latency = latencies.quantile(0.95)

        # 4. 绘制直方图
        plt.figure(figsize=(10, 6))

        # 使用直方图展示分布
        # bins 根据数据范围自动调整，或者可以设置为一个固定数字 (例如 bins=30)
        latencies.hist(bins=20, edgecolor='black', alpha=0.7, color='#1f77b4')

        # 标记平均值
        plt.axvline(avg_latency, color='red', linestyle='dashed', linewidth=2,
                    label=f'Average Latency: {avg_latency:.4f}s')

        # 标记 P95 延迟 (95% 的请求低于这个值)
        plt.axvline(p95_latency, color='orange', linestyle='dashdot', linewidth=2,
                    label=f'P95 Latency: {p95_latency:.4f}s')

        # 添加标签和标题
        plt.title('End-to-End Latency Distribution (RAG System)', fontsize=15)
        plt.xlabel('Latency (Seconds)', fontsize=12)
        plt.ylabel('Frequency (Count)', fontsize=12)
        plt.legend(loc='upper right')
        plt.grid(axis='y', alpha=0.5)

        # 自动调整 X 轴范围，使 P95 标记清晰可见
        plt.xlim(0, max(latencies.max() * 1.1, p95_latency * 1.2))

        plt.show()

        print(f"\n--- Latency Key Metrics ---")
        print(f"Total Samples: {len(latencies)}")
        print(f"Average Latency: {avg_latency:.4f} seconds")
        print(f"P95 Latency: {p95_latency:.4f} seconds (95% of queries are faster than this)")

    except FileNotFoundError:
        print(f"错误: 找不到文件 '{file_path}'。请检查文件路径是否正确。")
    except json.JSONDecodeError:
        print("错误: 无法解析 JSON 文件。请检查文件格式是否正确。")
    except Exception as e:
        print(f"发生错误: {e}")


if __name__ == "__main__":
    # 请确保您的 eval_time.json 文件与此脚本在同一目录下，或者修改路径
    plot_latency_distribution(file_path="data/dataset/eval_time.json")