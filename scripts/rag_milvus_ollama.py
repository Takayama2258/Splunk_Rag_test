#!/usr/bin/env python3
"""
Splunk DSDL Custom Algorithm: RAG (Retrieval Augmented Generation)
Using Milvus as vector store and Ollama as local LLM.

Usage in Splunk SPL:
  # インデックス作成 (fit)
  | inputlookup sample_logs.csv
  | fit RAGMilvusOllama text into rag_model

  # 検索・回答生成 (apply)
  | makeresults
  | eval question="sshで認証エラーが出ているホストはどれ？"
  | apply RAGMilvusOllama text as answer

Requirements:
  pip install pymilvus sentence-transformers requests
"""

import os
import json
import hashlib
import requests
import numpy as np
import pandas as pd

from pymilvus import (
    connections,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    utility,
)
from sentence_transformers import SentenceTransformer

# Splunk MLTK BaseAlgo import (DSDL container 内で利用可能)
try:
    from base import BaseAlgo
    from util.param_util import convert_params
    SPLUNK_ENV = True
except ImportError:
    # ローカル開発・テスト用スタブ
    SPLUNK_ENV = False
    class BaseAlgo:
        def __init__(self, options):
            pass


# ─────────────────────────────────────────
# 設定
# ─────────────────────────────────────────
MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = int(os.getenv("MILVUS_PORT", "19530"))

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "localhost")
OLLAMA_PORT = int(os.getenv("OLLAMA_PORT", "11434"))
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")  # ollama pull llama3.2

EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
COLLECTION_NAME = "splunk_rag_docs"
EMBED_DIM = 384
TOP_K = 5


# ─────────────────────────────────────────
# ユーティリティ関数
# ─────────────────────────────────────────

def connect_milvus():
    """Milvus に接続する"""
    connections.connect("default", host=MILVUS_HOST, port=MILVUS_PORT)


def get_or_create_collection() -> Collection:
    """コレクションを取得または新規作成する"""
    if utility.has_collection(COLLECTION_NAME):
        return Collection(COLLECTION_NAME)

    fields = [
        FieldSchema(name="id",        dtype=DataType.INT64,         is_primary=True, auto_id=True),
        FieldSchema(name="doc_hash",  dtype=DataType.VARCHAR,       max_length=64),
        FieldSchema(name="text",      dtype=DataType.VARCHAR,       max_length=4096),
        FieldSchema(name="source",    dtype=DataType.VARCHAR,       max_length=512),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR,  dim=EMBED_DIM),
    ]
    schema = CollectionSchema(fields, description="Splunk RAG document store")
    collection = Collection(COLLECTION_NAME, schema)

    # IVF_FLAT インデックス作成
    index_params = {
        "metric_type": "COSINE",
        "index_type": "IVF_FLAT",
        "params": {"nlist": 128},
    }
    collection.create_index("embedding", index_params)
    return collection


def embed_texts(texts: list[str], model: SentenceTransformer) -> np.ndarray:
    """テキストをベクトルに変換する"""
    # multilingual-e5 は "query: " / "passage: " プレフィックスが推奨
    prefixed = [f"passage: {t}" for t in texts]
    embeddings = model.encode(prefixed, normalize_embeddings=True)
    return embeddings


def upsert_documents(collection: Collection, texts: list[str], sources: list[str], model: SentenceTransformer):
    """ドキュメントを Milvus にアップサート（重複スキップ）する"""
    new_texts, new_sources, new_hashes = [], [], []

    # 既存 hash を取得してスキップ判定
    if collection.num_entities > 0:
        collection.load()
        existing_hashes = set()
        try:
            results = collection.query(expr='doc_hash != ""', output_fields=["doc_hash"], limit=16384)
            existing_hashes = {r["doc_hash"] for r in results}
        except Exception:
            pass
    else:
        existing_hashes = set()

    for text, source in zip(texts, sources):
        h = hashlib.md5(text.encode()).hexdigest()
        if h not in existing_hashes:
            new_texts.append(text)
            new_sources.append(source)
            new_hashes.append(h)

    if not new_texts:
        print("[RAG] No new documents to insert.")
        return 0

    embeddings = embed_texts(new_texts, model)

    entities = [
        new_hashes,
        new_texts,
        new_sources,
        embeddings.tolist(),
    ]
    collection.insert(entities)
    collection.flush()
    print(f"[RAG] Inserted {len(new_texts)} documents.")
    return len(new_texts)


def retrieve(query: str, collection: Collection, model: SentenceTransformer, top_k: int = TOP_K) -> list[dict]:
    """クエリに関連するドキュメントを Milvus から取得する"""
    collection.load()
    query_vec = model.encode([f"query: {query}"], normalize_embeddings=True)

    search_params = {"metric_type": "COSINE", "params": {"nprobe": 16}}
    results = collection.search(
        data=query_vec.tolist(),
        anns_field="embedding",
        param=search_params,
        limit=top_k,
        output_fields=["text", "source"],
    )

    hits = []
    for hit in results[0]:
        hits.append({
            "text": hit.entity.get("text"),
            "source": hit.entity.get("source"),
            "score": round(hit.distance, 4),
        })
    return hits


def generate_answer(question: str, context_docs: list[dict]) -> str:
    """Ollama を使って RAG 回答を生成する"""
    context = "\n\n".join(
        f"[文書 {i+1}] (出典: {d['source']}, 類似度: {d['score']})\n{d['text']}"
        for i, d in enumerate(context_docs)
    )

    prompt = f"""あなたは Splunk ログ分析の専門家です。
以下の参考文書のみを根拠として、ユーザーの質問に日本語で簡潔に答えてください。
根拠がない場合は「提供された情報からは判断できません」と答えてください。

=== 参考文書 ===
{context}

=== 質問 ===
{question}

=== 回答 ==="""

    url = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/generate"
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 512},
    }
    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


# ─────────────────────────────────────────
# DSDL カスタムアルゴリズムクラス
# ─────────────────────────────────────────

class RAGMilvusOllama(BaseAlgo):
    """
    Splunk DSDL カスタムアルゴリズム: Milvus + Ollama RAG

    fit パラメータ:
      text_field (str): ドキュメントとして使うフィールド名 (デフォルト: "text")
      source_field (str): 出典フィールド名 (デフォルト: "_raw")

    apply パラメータ:
      question_field (str): 質問フィールド名 (デフォルト: "question")
      top_k (int): 取得する文書数 (デフォルト: 5)
    """

    def __init__(self, options):
        super().__init__(options)
        self.model = SentenceTransformer(EMBED_MODEL)

        # オプションパース
        params = options.get("params", {})
        self.text_field     = params.get("text_field",     "text")
        self.source_field   = params.get("source_field",   "_raw")
        self.question_field = params.get("question_field", "question")
        self.top_k          = int(params.get("top_k",      TOP_K))

    def fit(self, df: pd.DataFrame, options: dict):
        """Splunk イベントを Milvus にインデックスする"""
        connect_milvus()
        collection = get_or_create_collection()

        texts   = df[self.text_field].fillna("").astype(str).tolist()
        sources = df.get(self.source_field, pd.Series(["splunk"] * len(df))).fillna("splunk").astype(str).tolist()

        inserted = upsert_documents(collection, texts, sources, self.model)
        df["rag_indexed"] = True
        df["rag_message"] = f"Indexed {inserted} new documents into Milvus."
        return df

    def apply(self, df: pd.DataFrame, options: dict):
        """質問フィールドを元に RAG 検索・回答生成する"""
        connect_milvus()
        collection = get_or_create_collection()

        answers, contexts, scores = [], [], []

        for _, row in df.iterrows():
            question = str(row.get(self.question_field, ""))
            if not question:
                answers.append("")
                contexts.append("")
                scores.append("")
                continue

            hits = retrieve(question, collection, self.model, top_k=self.top_k)
            answer = generate_answer(question, hits)

            answers.append(answer)
            contexts.append(json.dumps([h["text"][:200] for h in hits], ensure_ascii=False))
            scores.append(json.dumps([h["score"] for h in hits]))

        df["rag_answer"]  = answers
        df["rag_context"] = contexts
        df["rag_scores"]  = scores
        return df

    @staticmethod
    def register_codecs():
        """DSDL シリアライズ用 (モデル保存不要の場合は空でよい)"""
        pass


# ─────────────────────────────────────────
# スタンドアロン実行 (テスト用)
# ─────────────────────────────────────────

if __name__ == "__main__":
    print("=== RAG スタンドアロンテスト ===")

    # サンプルデータ
    sample_docs = pd.DataFrame({
        "text": [
            "2024-01-15 10:23:45 host=web01 action=failed user=admin msg='SSH authentication failed from 192.168.1.100'",
            "2024-01-15 10:24:01 host=web02 action=failed user=root msg='SSH authentication failed from 10.0.0.55'",
            "2024-01-15 10:25:10 host=db01 action=success user=deploy msg='SSH login successful from 172.16.0.1'",
            "2024-01-15 11:00:00 host=web01 action=failed msg='HTTP 500 Internal Server Error on /api/v1/users'",
            "2024-01-15 11:05:22 host=web03 action=blocked msg='Firewall blocked 192.168.1.100 after 10 failed attempts'",
            "2024-01-15 12:00:00 host=db01 msg='CPU usage 95% - slow query detected on table orders'",
        ],
        "_raw": ["splunk_index"] * 6,
    })

    algo = RAGMilvusOllama({"params": {}})

    print("\n--- fit: ドキュメントをインデックス ---")
    algo.fit(sample_docs.copy(), {})

    print("\n--- apply: 質問に回答 ---")
    questions = pd.DataFrame({
        "question": [
            "SSHで認証エラーが発生しているホストはどれ？",
            "不審なIPアドレスからの攻撃はありますか？",
        ]
    })
    result = algo.apply(questions, {})
    for _, row in result.iterrows():
        print(f"\nQ: {row['question']}")
        print(f"A: {row['rag_answer']}")
        print(f"参照スコア: {row['rag_scores']}")
