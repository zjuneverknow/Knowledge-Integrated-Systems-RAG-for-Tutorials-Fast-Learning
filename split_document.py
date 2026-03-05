# build_index.py

import os
import torch
from typing import List
from dotenv import load_dotenv

from langchain_community.document_loaders import (
    PDFPlumberLoader,
    TextLoader,
    CSVLoader,
    DirectoryLoader,
    WebBaseLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()


# ------------------------------------------------------------
# 1. 加载文档
# ------------------------------------------------------------
def load_documents(source: str) -> List[Document]:
    """
    自动根据文件类型加载文档。
    支持 PDF / TXT / CSV / 网页 / 目录。
    """

    if os.path.isdir(source):
        print(f"📁 Loading directory: {source}")
        loader = DirectoryLoader(source, glob="**/*.txt")
        return loader.load()

    if source.endswith(".pdf"):
        print(f"📄 Loading PDF: {source}")
        return PDFPlumberLoader(source).load()

    if source.endswith(".txt"):
        print(f"📄 Loading Text: {source}")
        return TextLoader(source).load()

    if source.endswith(".csv"):
        print(f"📊 Loading CSV: {source}")
        return CSVLoader(source).load()

    if source.startswith("http://") or source.startswith("https://"):
        print(f"🌐 Loading Webpage: {source}")
        return WebBaseLoader(source).load()

    raise ValueError("❌ Unsupported file type or path.")


# ------------------------------------------------------------
# 2. 分块
# ------------------------------------------------------------
def split_documents(docs: List[Document]) -> List[Document]:
    print(f"✂ Splitting documents (total {len(docs)} docs)...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=150,
        separators=["\nTable", "\n\n", "\n", ". ", " "],
    )

    chunks = splitter.split_documents(docs)
    print(f"📦 Total chunks created: {len(chunks)}")

    return chunks


# ------------------------------------------------------------
# 3. 向量化
# ------------------------------------------------------------
def build_faiss_index(chunks, save_path, embedding_model):
    """
    构建 FAISS 向量库，自动区分表格 chunk 与普通 chunk，并加入 metadata 标注。

    Args:
        chunks: 文档分块后的 List[Document]
        save_path: 保存向量库的路径

    Returns:
        保存路径
    """

    print("🧩 Step 1: 分离表格 chunk 与 普通 chunk ...")

    table_chunks = []
    normal_chunks = []

    for d in chunks:
        text = d.page_content

        # 简单 heuristic 判断是否是表格（你可以自行增强）
        is_table = (
            "Table" in text
            or "$" in text
            or "%" in text
            or "|" in text       # markdown 表格
            or "\t" in text      # 制表符
        )

        if is_table:
            d.metadata["chunk_type"] = "table"
            table_chunks.append(d)
        else:
            d.metadata["chunk_type"] = "text"
            normal_chunks.append(d)

    print(f"   ✔ 表格 chunks: {len(table_chunks)}")
    print(f"   ✔ 普通文本 chunks: {len(normal_chunks)}")

    # 合并全部 chunk
    all_chunks = table_chunks + normal_chunks

    print("\n🔍 Step 2: Initializing embedding model (bge-small-en)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    embeddings = HuggingFaceBgeEmbeddings(
        model_name=embedding_model,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True}
    )
    print(f"   ✔ Embedding device: {device}")

    print("\n🧠 Step 3: Generating embeddings & building FAISS index...")
    vectorstore = FAISS.from_documents(all_chunks, embeddings)

    print(f"\n💾 Step 4: Saving FAISS index to: {save_path}")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    vectorstore.save_local(save_path)

    print("\n🎉 FAISS index build & save DONE!")
    return save_path


# ------------------------------------------------------------
# 4. 主程序
# ------------------------------------------------------------
def main():
    SOURCE = "investment.pdf"        # 👉 你可以改成目录或网页
    SAVE_PATH = os.getenv("RAG_INDEX_PATH", "data/new_faiss_index")   # 👉 存储目录
    docs = load_documents(SOURCE)    # 加载文档
    chunks = split_documents(docs)   # 分块

    # choose model
    # text-embedding-3-small
    # BAAI/bge-small-en
    build_faiss_index(chunks, SAVE_PATH, embedding_model="BAAI/bge-small-en")


if __name__ == "__main__":
    main()
