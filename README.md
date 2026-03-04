# Splunk DSDL × Milvus × Ollama — RAG 練習プロジェクト

Splunk の **DSDL (Deep Learning Toolkit)** を使って、ローカル環境で動く
RAG (Retrieval Augmented Generation) パイプラインを構築する練習リポジトリです。

## スタック

| コンポーネント | 役割 | 起動方法 |
|---|---|---|
| Splunk MLTK + DSDL | ML実行環境 / SPLとの統合 | Splunk Enterprise + App |
| **Milvus** | ベクトルDB (埋め込み保存・検索) | `milvus-docker-compose.yml` |
| **Ollama** | ローカルLLM (llama3.2 で回答生成) | `ollama-docker-compose.yml` |
| sentence-transformers | テキスト埋め込み生成 | Python ライブラリ |

## ディレクトリ構成

```
.
├── notebooks/
│   └── rag_pipeline_demo.ipynb   # メインデモ (DSDL Jupyter 上で実行)
├── scripts/
│   └── rag_milvus_ollama.py      # DSDL カスタムアルゴリズム (BaseAlgo 継承)
├── data/
│   └── sample_logs.csv           # テスト用サンプルログ
├── compose/                      # compose ファイル置き場 (wget で取得済みを移動)
├── requirements.txt
└── README.md
```

## セットアップ手順

### 1. Docker Compose 起動

```bash
# Milvus (ベクトルDB)
docker compose -f milvus-docker-compose.yml up -d

# Ollama (ローカルLLM)
docker compose -f ollama-docker-compose.yml up -d

# LLM モデルのダウンロード
docker exec -it ollama ollama pull llama3.2
```

### 2. Python 依存パッケージのインストール

```bash
pip install -r requirements.txt
```

### 3. Jupyter Notebook を実行

DSDL コンテナの Jupyter 上で `notebooks/rag_pipeline_demo.ipynb` を開いて
セルを順番に実行してください。

## RAG パイプライン概要

```
Splunk イベント (_raw フィールド)
        │
        │ テキスト埋め込み (multilingual-e5-small, 384次元)
        ▼
    Milvus (COSINE 類似度 / IVF_FLAT インデックス)
        │
        │ TOP-K 類似文書取得
        ▼
    Ollama /api/generate (llama3.2)
        │
        │ 自然言語回答
        ▼
   Splunk ダッシュボード
```

## Splunk SPL での使い方

```spl
// Step 1: ログをインデックス (fit)
| inputlookup sample_logs.csv
| fit RAGMilvusOllama text into rag_model

// Step 2: 質問に回答 (apply)
| makeresults
| eval question="SSH認証エラーが多いホストは？"
| apply RAGMilvusOllama question as answer
| table question, rag_answer, rag_context, rag_scores
```

## カスタムアルゴリズムのパラメータ

| パラメータ | デフォルト | 説明 |
|---|---|---|
| `text_field` | `text` | fit 時のドキュメントフィールド |
| `source_field` | `_raw` | 出典として記録するフィールド |
| `question_field` | `question` | apply 時の質問フィールド |
| `top_k` | `5` | 取得する類似文書数 |

## 環境変数

| 変数 | デフォルト | 説明 |
|---|---|---|
| `MILVUS_HOST` | `localhost` | Milvus ホスト |
| `MILVUS_PORT` | `19530` | Milvus ポート |
| `OLLAMA_HOST` | `localhost` | Ollama ホスト |
| `OLLAMA_PORT` | `11434` | Ollama ポート |
| `OLLAMA_MODEL` | `llama3.2` | 使用する Ollama モデル |
| `EMBED_MODEL` | `intfloat/multilingual-e5-small` | 埋め込みモデル |
