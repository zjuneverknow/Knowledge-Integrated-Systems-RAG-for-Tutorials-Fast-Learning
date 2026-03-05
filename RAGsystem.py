import os
import time
from dotenv import load_dotenv

import torch
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from typing import List, Tuple
from langchain_community.retrievers import BM25Retriever

load_dotenv()


# --- Retaining Original Configuration ---
INDEX_PATH = os.getenv("RAG_INDEX_PATH", "data/new_faiss_index")


# ----------------------------------------------------
# 1. Defining the RAG System Class
# ----------------------------------------------------
class RagSystem:
    def __init__(
            self,
            index_path: str = INDEX_PATH,
            deepseek_key: str | None = None,
            embedding: str = "BAAI/bge-small-en",
            retriever_type: str = "mmr"  # 默认为 "mmr", 可选 "hybrid"
    ):
        """
        Initializes all components of the RAG system: LLM, Embedding, Retriever, and RAG Chain.
        """
        print("Initializing RAG System components...")
        self.retriever_type = retriever_type.lower()
        api_key = deepseek_key or os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("Missing DEEPSEEK_API_KEY. Set it in your environment before running.")
        os.environ["DEEPSEEK_API_KEY"] = api_key

        # 1. LLM Initialization
        self.llm = ChatDeepSeek(model="deepseek-chat", temperature=0)

        # 2. Embedding Model Initialization
        model_name = embedding
        model_kwargs = {"device": "cuda" if torch.cuda.is_available() else "cpu"}
        encode_kwargs = {"normalize_embeddings": True}
        self.embeddings = HuggingFaceBgeEmbeddings(
            model_name=model_name, model_kwargs=model_kwargs, encode_kwargs=encode_kwargs
        )

        # 3. VectorStore Initialization
        try:
            self.vectorstore = FAISS.load_local(
                index_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
        except Exception as e:
            print(f"Error loading FAISS index: {e}. Please ensure '{index_path}' exists.")
            raise

        # =======================================================
        # 4. Retriever Branching Logic (MMR vs Hybrid)
        # =======================================================

        # 基础向量检索器 (无论是 MMR 还是 Hybrid 都需要它)
        vector_retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.9}
        )

        if self.retriever_type == "mmr":
            # 分支 1: 纯向量检索
            self.retriever = vector_retriever
            print("Retriever configured: MMR (Vector).")

        elif self.retriever_type == "hybrid":
            # 分支 2: 混合检索 (Vector + BM25)
            print("Configuring Hybrid Retriever (Vector + BM25)...")
            try:
                # 技巧：直接从 FAISS 的内存存储中提取所有文档对象
                # 这样就不需要通过参数传入 documents 列表了
                all_docs = list(self.vectorstore.docstore._dict.values())

                if not all_docs:
                    raise ValueError("VectorStore docstore appears empty, cannot init BM25.")

                # 初始化 BM25 检索器
                bm25_retriever = BM25Retriever.from_documents(all_docs)
                bm25_retriever.k = 5  # 保持与向量检索一致

                # 构建集成检索器 (Ensemble)
                # 权重: 50% 向量 (语义), 50% BM25 (关键词)
                self.retriever = EnsembleRetriever(
                    retrievers=[vector_retriever, bm25_retriever],
                    weights=[0.5, 0.5]
                )
                print("Retriever configured: Hybrid (Ensemble).")

            except Exception as e:
                print(f"⚠️ Error initializing Hybrid retriever: {e}")
                print("Fallback to standard MMR Vector retriever.")
                self.retriever = vector_retriever

        else:
            raise ValueError(f"Unknown retriever_type: '{self.retriever_type}'. Supported: 'mmr', 'hybrid'.")

        # 5. RAG Chain Construction
        system_prompt = (
            "You are a professional investment analysis assistant. Please answer the user's question concisely and accurately based on the provided Context."
            "If the context does not contain the relevant information, please explicitly state 'I cannot find the answer in the provided materials.'. Your answer is not longer than 20 words."
            "\n\nContext: {context}"
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])

        document_chain = create_stuff_documents_chain(self.llm, prompt)
        self.rag_chain = create_retrieval_chain(self.retriever, document_chain)

        print("RAG System initialization complete.")

    def run_inference(self, query: str) -> Tuple[str, List[str], float]:
        """
        Runs the RAG chain inference and returns the answer and contexts.
        """
        start_time = time.time()  # 记录开始时间
        response = self.rag_chain.invoke({"input": query})
        end_time = time.time()  # 记录结束时间
        latency = end_time - start_time  # 计算延迟

        answer = response["answer"]
        # Extract the list of retrieved context texts
        contexts = [doc.page_content for doc in response["context"]]

        return answer, contexts, latency


# ----------------------------------------------------
# 2. Running Your Original Test Query
# ----------------------------------------------------
if __name__ == "__main__":
    # Instantiate the RAG System
    try:
        my_rag_system = RagSystem()

        # Your original query
        query = "Where are newly issued securities first sold to investors?"

        # Run inference
        answer, contexts, latency = my_rag_system.run_inference(query)

        print("\n" + "=" * 50)
        print(f"User Query: {query}")
        print("=" * 50)
        print("Final Answer:")
        print(answer)
        print(f"Latency: {latency:.3f}s")

        print("\n--- Retrieved Context Information (for Ragas evaluation) ---")
        # Print the retrieved document chunks
        for i, context_text in enumerate(contexts):
            # For brevity, only print the first 100 characters
            print(f"  [{i + 1}] Context Snippet: {context_text}...")

    except Exception as e:
        print(f"Failed to run RAG system: {e}")
