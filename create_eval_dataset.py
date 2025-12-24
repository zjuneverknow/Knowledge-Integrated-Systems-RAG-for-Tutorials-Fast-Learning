import json
import os

import pandas as pd
import torch
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from typing import List, Dict, Any, Tuple
from RAGsystem import RagSystem
from typing import List, Dict, Any, Optional

DEEPSEEK_KEY = "sk-3607d271ba3049349c2cefee5c4b6925"
os.environ["DEEPSEEK_API_KEY"] = DEEPSEEK_KEY
INDEX_PATH = "data/faiss_index"


def load_qa_data_for_rag(json_file_path: str) -> Optional[pd.DataFrame]:
    """
    读取只包含 'question' 和 'answer' 字段的 JSON 文件，并转换为 DataFrame。

    Args:
        json_file_path: JSON 文件的路径。

    Returns:
        包含 QA 数据的 Pandas DataFrame，如果加载失败则返回 None。
    """
    print(f"正在读取 QA 数据文件: {json_file_path}")

    # 1. 读取 JSON 文件
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"错误：文件 {json_file_path} 未找到。请检查路径。")
        return None
    except json.JSONDecodeError:
        print("错误：JSON 文件解码失败。请确保文件是正确的列表字典结构。")
        return None

    # 2. 转换为 Pandas DataFrame
    # DataFrame 结构清晰，便于后续循环和添加新的列
    df = pd.DataFrame(data)

    # 3. 验证关键字段
    if 'question' not in df.columns or 'answer' not in df.columns:
        print("警告：数据集中缺少 'question' 或 'answer' 关键字段。")
        return None

    print(f"成功加载 {len(df)} 条 QA 数据。")
    return df


def get_eval_dataset(qa_df: pd.DataFrame, rag_system) -> pd.DataFrame:
    data_list = []
    for index, row in qa_df.iterrows():
        q_text = row['question']
        a_gold = row['answer']
        answer, contexts, latency= rag_system.run_inference(q_text)
        data_list.append({
            "question": q_text,
            "ground_truth": a_gold,
            "answer": answer,
            "contexts": contexts,  # 必须是列表 (list) of strings
            "latency": latency
        })
    df = pd.DataFrame(data_list)
    return df


if __name__ == "__main__":

    # 假设您的 JSON 文件名为 'my_bodie_qa.json'
    json_path = 'data/dataset/QA.json'
    qa_df = load_qa_data_for_rag(json_path)
    split_index = len(qa_df) // 10
    small_qa_df = qa_df.iloc[:split_index]
    #small_qa_df = qa_df
    my_rag = RagSystem(index_path="data/new_faiss_index" ,retriever_type="hybrid")
    final_df = get_eval_dataset(small_qa_df, my_rag)
    final_df.to_json(
        'data/dataset/eval_time.json',
        orient='records',
        lines=False,
        force_ascii=False,
        indent=4
    )

