import os
import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from ragas import evaluate
from ragas.metrics import faithfulness, context_precision, answer_similarity
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

load_dotenv()


# ==========================
#   API 配置
# ==========================
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://jeniya.top/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("Missing OPENAI_API_KEY. Set it in your environment before running evaluation.")

os.environ["OPENAI_API_BASE"] = OPENAI_BASE_URL
os.environ["OPENAI_BASE_URL"] = OPENAI_BASE_URL


# ==========================
#   LangChain LLM & Embedding
# ==========================
llm = ChatOpenAI(
    model="gpt-4o",
    openai_api_key=OPENAI_API_KEY,
    openai_api_base=OPENAI_BASE_URL,
    temperature=0.7,
)

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=OPENAI_API_KEY,
    openai_api_base=OPENAI_BASE_URL,
)

evaluator_llm = LangchainLLMWrapper(llm)
embedder = LangchainEmbeddingsWrapper(embeddings)


# ==========================
#   Ragas 同步评估
# ==========================
metrics = [faithfulness, context_precision, answer_similarity]


def main():
    # 读取数据
    df = pd.read_json("data/dataset/eval_data_3.json", orient="records")
    ragas_dataset = Dataset.from_pandas(df)

    print("开始进行 Ragas 同步评估...（无异步）")

    # ★ 同步 evaluate（阻塞）
    result = evaluate(
        ragas_dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=embedder,
    )

    # 输出结果
    results_df = result.to_pandas()
    out_path = "result/eval_result_3.csv"
    results_df.to_csv(out_path, index=False)

    print("评估完成，已保存：", out_path)


if __name__ == "__main__":
    main()
