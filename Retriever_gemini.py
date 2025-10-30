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


class QueryStructure(BaseModel):
    """사용자 쿼리의 구조화된 표현"""
    
    table_type: Optional[List[str]] = Field(  # List[str]로 변경
        default=None,
        description="테이블 타입: INQUIRY, RESPONSE, INSPECTION 리스트 또는 null"
    )
    author: Optional[str] = Field(
        default=None,
        description="작성자 이름 또는 null"
    )
    date_from: Optional[str] = Field(
        default=None,
        description="시작 날짜 (YYYY-MM-DD 형식) 또는 null"
    )
    date_to: Optional[str] = Field(
        default=None,
        description="종료 날짜 (YYYY-MM-DD 형식) 또는 null"
    )
    semantic_query: str = Field(
        ...,
        description="의미 검색할 핵심 키워드나 문장"
    )

class LlamaIndexRAGService:
    """LlamaIndex 기반 RAG 서비스"""
    
    def __init__(
        self,
        embedding_model_path: str = "./models/KR-SBERT-V40K-klueNLI-augSTS",
        llm_model_path: str = "./models/Qwen2-1.5B-Instruct",
        chroma_persist_dir: str = "./chroma_db",
        collection_name: str = "devis_rag"
    ):
        """
        Args:
            embedding_model_path: 임베딩 모델 로컬 경로
            llm_model_path: Qwen2 모델 로컬 경로
            chroma_persist_dir: ChromaDB 저장 경로
            collection_name: ChromaDB 컬렉션 이름
        """
        print("=" * 80)
        print("LlamaIndex RAG Service 초기화")
        print("=" * 80)
        
        # 1. 임베딩 모델 로드
        print("\n[1/5] 임베딩 모델 로드 중...")
        self.embed_model = HuggingFaceEmbedding(
            model_name=embedding_model_path,
            device="cuda" if torch.cuda.is_available() else "cpu"
        )
        print("  ✓ 임베딩 모델 로드 완료")
        
        # 2. LLM 모델 로드 (Qwen2)
        # print("\n[2/5] LLM 모델 로드 중...")
        # self.llm = HuggingFaceLLM(
        #     model_name=llm_model_path,
        #     tokenizer_name=llm_model_path,
        #     device_map="auto",
        #     model_kwargs={
        #         "torch_dtype": torch.float16,
        #         "trust_remote_code": True
        #     },
        #     generate_kwargs={
        #         "temperature": 0.1,
        #         "do_sample": False
        #     }
        # )
        # print("  ✓ LLM 모델 로드 완료")
        
        # 3. ChromaDB 연결
        print("\n[3/5] ChromaDB 연결 중...")
        chroma_client = chromadb.PersistentClient(
            path=chroma_persist_dir,
            settings=Settings(anonymized_telemetry=False)
        )
        
        chroma_collection = chroma_client.get_collection(collection_name)
        self.vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        print(f"  ✓ ChromaDB 연결 완료 (컬렉션: {collection_name})")
        
        # 4. VectorStoreIndex 생성
        print("\n[4/5] VectorStoreIndex 생성 중...")
        storage_context = StorageContext.from_defaults(vector_store=self.vector_store)
        
        self.index = VectorStoreIndex.from_vector_store(
            vector_store=self.vector_store,
            storage_context=storage_context,
            embed_model=self.embed_model
        )
        print("  ✓ VectorStoreIndex 생성 완료")
        
        # 5. LLMTextCompletionProgram 초기화
        # print("\n[5/5] Query Parser (LLMTextCompletionProgram) 초기화 중...")
        # self.query_parser = self._create_query_parser()
        # print("  ✓ Query Parser 초기화 완료")
        
        print("\n" + "=" * 80)
        print("초기화 완료!")
        print("=" * 80)
    
    def _parse_query(self, user_query: str) -> QueryStructure:

        current_date = datetime.now().strftime("%Y-%m-%d")

        # 환경 변수에서 API 키 가져오기 (보안상 권장)
        # API_KEY = os.getenv("GEMINI_API_KEY")
        # if not API_KEY:
        #     raise ValueError("환경 변수 GEMINI_API_KEY가 설정되어 있지 않습니다.")

        # Gemini API URL
        url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key=AIzaSyBkE4yPYBbgN2-zEbTjzsS0CsDfmoSynJc"

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": f"""당신은 사용자의 자연어 쿼리를 분석하여 구조화된 쿼리로 변환하는 전문가입니다.

현재 날짜: {current_date}
사용자 쿼리: {user_query}

규칙:
1. table_type:
   - 리스트 형태로 반환
   - "기술 지원", "기술 지원 내역", "지원 내역", "문의", "질문" → "INQUIRY" 포함
   - "기술 지원", "기술 지원 내역", "지원 내역", "응답", "답변" → "RESPONSE" 포함
   - "점검", "정기 점검", "점검 내역" → ["INSPECTION"] 반환
   - "모든 문서", "전체" → ["INQUIRY", "RESPONSE", "INSPECTION"] 반환
   - 해당 없으면 null

2. 날짜 처리(date_from, date_to):
   - [date_from, date_to]가 사용자가 언급한 날짜 범위와 일치하도록
   - "최근 한 달" → date_from은 30일 전, date_to는 오늘
   - "이번 주" → date_from은 이번 주 월요일, date_to는 오늘
   - "작년" → date_from은 작년 1월 1일, date_to는 작년 12월 31일
   - 구체적 날짜는 YYYY-MM-DD 형식으로 변환
   - 날짜 언급이 없으면 null

3. author:
   - 작성자나 담당자 이름이 언급되면 추출
   - 없으면 null

4. semantic_query:
   - 기술적 내용, 주제, 키워드 등을 추출
   - 필터 조건(날짜, 작성자, 타입)이 아닌 검색 대상 내용만 포함

위 쿼리를 분석하여 table_type, author, date_from, date_to, semantic_query가 포함된 md포맷이 아닌 순수 json으로만 답하세요."""}
                    ]
                }
            ]
        }

        headers = {
            "Content-Type": "application/json"
        }

        # print(payload["contents"][0]["parts"][0]["text"].format(user_query=user_query))
        response = requests.post(url, headers=headers, data=json.dumps(payload))

        if response.status_code == 200:
            result = response.json()
            result=result["candidates"][0]["content"]["parts"][0]["text"]
            result=json.loads(result[7:-4])
            return QueryStructure(
                table_type=result["table_type"],
                author=result["author"],
                date_from=result["date_from"],
                date_to=result["date_to"],
                semantic_query=result["semantic_query"]
            )
            # print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print(f"Error {response.status_code}: {response.text}")
            return QueryStructure(
                table_type="",
                author="",
                date_from="",
                date_to="",
                semantic_query=user_query
            )
    
    def _build_metadata_filters(self, query_structure: QueryStructure) -> Optional[MetadataFilters]:
        """
        QueryStructure를 LlamaIndex MetadataFilters로 변환
        
        Args:
            query_structure: 파싱된 QueryStructure 객체
            
        Returns:
            MetadataFilters 객체 또는 None
        """
        filter_list = []
        
        # table_type 필터
        if query_structure.table_type:
            table_types = (
                query_structure.table_type 
                if isinstance(query_structure.table_type, list) 
                else [query_structure.table_type]
            )
            filter_list.append(
                MetadataFilter(
                    key="table_type",
                    value=table_types,  # 리스트로 전달
                    operator=FilterOperator.IN
                )
            )
        
        # author 필터
        if query_structure.author:
            filter_list.append(
                MetadataFilter(
                    key="author",
                    value=query_structure.author,
                    operator=FilterOperator.EQ
                )
            )
        
        # date 필터 - ChromaDB는 $gte/$lte에 숫자만 허용하므로 문자열 비교 사용
        # date 컬럼이 "YYYY-MM-DD" 형식 문자열이라고 가정
        if query_structure.date_from and query_structure.date_to:
            # 날짜 범위가 둘 다 있는 경우
            # date >= date_from AND date <= date_to
            # ChromaDB는 문자열에 대해 $gte/$lte를 지원하지 않으므로
            # 필터를 사용하지 않고 검색 후 후처리하거나, 정수 변환 필요
            # 여기서는 필터 없이 진행 (후처리 필요)
            print(f"  ⚠ 날짜 필터는 검색 후 후처리됩니다 (date_from={query_structure.date_from}, date_to={query_structure.date_to})")
        elif query_structure.date_from:
            print(f"  ⚠ 날짜 필터는 검색 후 후처리됩니다 (date_from={query_structure.date_from})")
        elif query_structure.date_to:
            print(f"  ⚠ 날짜 필터는 검색 후 후처리됩니다 (date_to={query_structure.date_to})")
        
        if not filter_list:
            return None
        
        return MetadataFilters(filters=filter_list)
    
    def _filter_by_date(self, results: List[Dict[str, Any]], query_structure: QueryStructure) -> List[Dict[str, Any]]:
        """
        검색 결과를 날짜로 필터링 (후처리)
        
        Args:
            results: 검색 결과
            query_structure: QueryStructure 객체
            
        Returns:
            날짜 필터링된 결과
        """
        if not query_structure.date_from and not query_structure.date_to:
            return results
        
        filtered_results = []
        for result in results:
            date_value = result["metadata"].get("date")
            if not date_value:
                continue
            
            # 날짜 비교 (문자열 형식 "YYYY-MM-DD"로 가정)
            if query_structure.date_from and date_value < query_structure.date_from:
                print(f"Skipping {date_value} < {query_structure.date_from}")
                continue
            if query_structure.date_to and date_value > query_structure.date_to:
                print(f"Skipping {date_value} > {query_structure.date_to}")
                continue
            
            filtered_results.append(result)
        
        return filtered_results
    
    def search(self, user_query: str, top_k: int = 1000) -> List[Dict[str, Any]]:
        """
        사용자 쿼리로 검색 수행
        
        Args:
            user_query: 사용자의 자연어 쿼리
            top_k: 반환할 최대 결과 수
            
        Returns:
            검색 결과 리스트 [{id, score, metadata, text}, ...]
        """
        print("\n" + "=" * 80)
        print(f"사용자 쿼리: {user_query}")
        print("=" * 80)
        
        # 1. 쿼리 파싱 (LLMTextCompletionProgram)
        print("\n[단계 1] 쿼리 파싱 중 (Pydantic Program)...")
        query_structure = self._parse_query(user_query)
        
        print("\n파싱 결과 (QueryStructure):")
        print(f"  - table_type: {query_structure.table_type}")
        print(f"  - author: {query_structure.author}")
        print(f"  - date_from: {query_structure.date_from}")
        print(f"  - date_to: {query_structure.date_to}")
        print(f"  - semantic_query: {query_structure.semantic_query}")
        
        # 2. MetadataFilters 생성
        metadata_filters = self._build_metadata_filters(query_structure)
        
        if metadata_filters:
            print(f"\n메타데이터 필터 적용: {len(metadata_filters.filters)}개")
            for f in metadata_filters.filters:
                print(f"  - {f.key} {f.operator.value} {f.value}")
        else:
            print("\n메타데이터 필터 없음 (순수 의미 검색)")
        
        # 3. Retriever 생성 및 검색
        print("\n[단계 2] ChromaDB 검색 중...")
        retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=top_k,
            filters=metadata_filters
        )
        
        # 검색 실행
        nodes = retriever.retrieve(query_structure.semantic_query)
        
        print(f"\n검색 결과 (필터 전): {len(nodes)}건")
        
        # 4. 결과 포맷팅
        results = []
        for i, node in enumerate(nodes, 1):
            result = {
                "id": node.node_id,  # ChromaDB의 unique ID
                "score": node.score,  # 유사도 점수
                "metadata": node.metadata,
                "text": node.text
            }
            results.append(result)
        
        # 5. 날짜 필터링 (후처리)
        if query_structure.date_from or query_structure.date_to:
            results = self._filter_by_date(results, query_structure)
            print(f"검색 결과 (날짜 필터 후): {len(results)}건")
        
        # 6. 결과 출력
        print(f"\n최종 검색 결과: {len(results)}건")
        for i, result in enumerate(results, 1):
            print(f"\n결과 {i}:")
            print(f"  ID: {result['id']}")
            print(f"  Score: {result['score']:.4f}")
            print(f"  Metadata: {json.dumps(result['metadata'], ensure_ascii=False)}")
            print(f"  Text (요약): {result['text'][:100]}...")
        
        return results
    
    def get_unique_ids(self, results: List[Dict[str, Any]]) -> List[str]:
        """
        검색 결과에서 unique ID 목록 추출
        
        Args:
            results: search() 메서드의 반환값
            
        Returns:
            unique ID 리스트 (RDB 쿼리용)
        """
        ids = [result["id"] for result in results]
        print(f"\nRDB 쿼리용 ID 목록 ({len(ids)}개):")
        for id in ids:
            print(f"  - {id}")
        return ids
    
    def extract_table_and_pk(self, unique_ids: List[str]) -> Dict[str, List[str]]:
        """
        unique ID를 테이블별로 분류하고 PK 추출
        
        Args:
            unique_ids: ChromaDB의 unique ID 리스트 (예: ["INQUIRY_123", "RESPONSE_456"])
            
        Returns:
            테이블별 PK 딕셔너리 {"INQUIRY": ["123"], "RESPONSE": ["456"]}
        """
        table_pks = {}
        
        for unique_id in unique_ids:
            # ID 형식: "TABLE_TYPE_PK"
            parts = unique_id.split("_", 1)
            if len(parts) == 2:
                table_type, pk = parts
                if table_type not in table_pks:
                    table_pks[table_type] = []
                table_pks[table_type].append(pk)
        
        print("\n테이블별 PK 추출:")
        for table_type, pks in table_pks.items():
            print(f"  - {table_type}: {len(pks)}건")
        
        return table_pks
