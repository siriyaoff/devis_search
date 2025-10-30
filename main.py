from fastapi import FastAPI
from contextlib import asynccontextmanager

import json
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from pydantic import BaseModel, Field
import requests

# LlamaIndex imports
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
# from llama_index.llms.huggingface import HuggingFaceLLM
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.vector_stores import MetadataFilters, MetadataFilter, FilterOperator
# from llama_index.core.program import LLMTextCompletionProgram
from llama_index.core.output_parsers import PydanticOutputParser

# ChromaDB
import chromadb
from chromadb.config import Settings

# Transformers
import torch

from Retriever_gemini import LlamaIndexRAGService


# 요청 데이터 모델
class TextInput(BaseModel):
    prompt: str

# 응답 데이터 모델
class TextResponse(BaseModel):
    queries: List[str]

service = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 서버 시작 시
    global service
    service = LlamaIndexRAGService(
        embedding_model_path="./models/KR-SBERT-V40K-klueNLI-augSTS",
        llm_model_path="./models/Qwen2-1.5B-Instruct",
        chroma_persist_dir="./chroma_db",
        collection_name="devis_rag"
    )
    yield
    # 서버 종료 시
    print("서버 종료 중...")

app = FastAPI(lifespan=lifespan)

@app.post("/search", response_model=TextResponse)
async def process_text(input_data: TextInput):
    if service is None:
        return {"queries": [], "error": "Service not initialized"}
    
    query = input_data.prompt
    resultQuery = []

    infResults=service.search(query)
    unique_ids = service.get_unique_ids(infResults)

    # 테이블별 PK 추출 (RDB 쿼리용)
    table_pks = service.extract_table_and_pk(unique_ids)

    for table_type, pks in table_pks.items():
        pk_column = {
            "INQUIRY": "INQ_ID",
            "RESPONSE": "RES_ID",
            "INSPECTION": "INSP_ID"
        }.get(table_type, "ID")
        
        pk_list = "', '".join(pks)
        sql = f"SELECT * FROM {table_type} WHERE {pk_column} IN ('{pk_list}')"
        resultQuery.append(sql)
    return {"queries": resultQuery}

# 실행 방법:
# 1. 설치: pip install fastapi uvicorn
# 2. 실행: uvicorn main:app --reload --port 8090
# 3. 테스트: http://localhost:8090/docs 접속
# 
# curl 테스트:
# curl -X POST "http://localhost:8090/search" \
#      -H "Content-Type: application/json" \
#      -d '{"text": "안녕하세요"}'