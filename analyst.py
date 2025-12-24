import pandas as pd
import os  # 导入os库用于检查文件是否存在


def calculate_average_metrics(file_path):
    """
    读取指定 CSV 文件中的 'faithfulness', 'context_precision', 'answer_similarity' 列，
    计算它们的平均值，并自动跳过所有空值 (NaN)。

    Args:
        file_path (str): result.csv 文件的路径。

    Returns:
        dict: 包含计算出的每个指标平均值的字典。如果文件不存在或指标不存在，
              则返回相应的错误信息。
    """
    # 检查文件是否存在
    if not os.path.exists(file_path):
        return {"error": f"错误：文件未找到，请检查路径: {file_path}"}

    try:
        # 1. 读取 CSV 文件
        # 参数 `encoding='utf-8'` 确保能正确处理大多数字符
        df = pd.read_csv(file_path, encoding='utf-8')
    except Exception as e:
        return {"error": f"读取文件时发生错误: {e}"}

    # 2. 定义需要计算平均值的列名
    metrics = ['faithfulness', 'context_precision', 'answer_similarity']

    # 过滤出实际存在于DataFrame中的列
    available_metrics = [m for m in metrics if m in df.columns]

    if not available_metrics:
        return {
            "error": "错误：文件中未找到任何所需的指标列 ('faithfulness', 'context_precision', 'answer_similarity')。"}

    # 3. 计算平均值
    # pandas 的 .mean() 方法默认就会**自动跳过**空值 (NaN)

    average_results = {}
    for metric in available_metrics:
        # 使用 .mean() 计算平均值
        # 使用 .dropna() 确保即使列中包含非数字类型（如字符串）也能只对数字求平均
        # 实际操作中，如果这些列应该是浮点数，可以直接使用 df[metric].mean()
        # 这里为了稳健性，确保数据类型正确后再计算
        try:
            # 尝试将列转换为数字类型，无法转换的值会被设为 NaN
            numeric_series = pd.to_numeric(df[metric], errors='coerce')

            # 计算平均值，跳过 NaN
            avg = numeric_series.mean()

            # 检查是否有有效值被用于计算（防止所有值都是NaN或非数字）
            if numeric_series.dropna().empty:
                average_results[metric] = "无有效数值"
            else:
                average_results[metric] = avg

        except Exception as e:
            average_results[metric] = f"计算错误: {e}"

    return average_results


# --- 示例用法 ---
# 假设你的文件名为 'result.csv' 并且和你的Python脚本在同一目录下
file_name = 'result/eval_result_2.csv'

results = calculate_average_metrics(file_name)

print("\n--- 计算结果 ---")
if "error" in results:
    print(results["error"])
else:
    for metric, avg in results.items():
        print(f"指标 '{metric}' 的平均值: {avg:.4f}" if isinstance(avg, float) else f"指标 '{metric}' 的结果: {avg}")