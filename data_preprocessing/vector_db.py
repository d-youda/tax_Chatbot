from sentence_transformers import SentenceTransformer
import os
import pickle
import faiss
import numpy as np
from pypdf import PdfReader
from docx import Document
import time

class VectorStore:
    def __init__(self, model_name='jhgan/ko-sroberta-multitask', embedding_dim=768):
        """
        VectorStore 초기화
        :param model_name: 사용할 SentenceTransformer 모델 이름. 한국어에 특화된 모델을 기본값으로 사용합니다.
        :param embedding_dim: 임베딩 벡터의 차원. 'jhgan/ko-sroberta-multitask' 모델은 768 차원입니다.
        """
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = embedding_dim
        # FAISS 인덱스 초기화 (L2 거리를 사용하는 Flat 인덱스)
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.documents = []

    def chunk_data(self, full_text, chunk_size):
        import tiktoken

        #청킹
        encoder = tiktoken.encoding_for_model("gpt-4o")
        total_encoding = encoder.encode(full_text)
        total_token_count = len(total_encoding)
        print(f"[INFO] 청킹 전 전체 토큰 개수 : {total_token_count}")

        text_list = [] #청킹하여 저장해둘 리스트
        for i in range(0, total_token_count,  chunk_size):
            chunk = total_encoding[i:i+chunk_size]
            decode = encoder.decode((chunk))
            text_list.append(decode)
        
        print(f"[INFO] 청킹 후 토큰 개수 {len(text_list)}")
        return text_list
        
    def load_docx(self, doc_path: str,chunk_size):
        
        """
        .docx파일을 열어, 인코딩할 수 있는 형태로 만드는 함수
        args : doc_path : 추가할 문서의 위치 
        """
        
        documents = Document(doc_path) #워드 파일 받아오기
        full_text = ''
        for paragraph in documents.paragraphs:
            full_text += paragraph.text + '\n'

        print("[INFO] .docx파일을 읽는데 성공하였습니다.")
        print("파일 청킹을 진행합니다.")
        text_list = self.chunk_data(full_text, chunk_size)

        return text_list


    
    def add_documents(self, docs: list[str]):
        """
        문서들을 벡터화하여 인덱스에 추가합니다.
        :param docs: 추가할 문서들의 리스트 (list of strings)
        """
        if not docs:
            print("[ERROR]No documents to add.")
            return

        # 문서들을 임베딩으로 변환
        embeddings = self.model.encode(docs, convert_to_tensor=False, show_progress_bar=True)
        # FAISS 인덱스에 벡터 추가
        self.index.add(np.array(embeddings).astype('float32'))
        # 원본 문서 저장
        self.documents.extend(docs)
        print(f"Added {len(docs)} documents. Total documents in store: {self.index.ntotal}")

    def search(self, query: str, k: int = 5):
        """
        주어진 쿼리와 가장 유사한 k개의 문서를 검색합니다.
        :param query: 검색할 쿼리 문자열
        :param k: 반환할 결과의 수
        :return: (유사도 점수 리스트, 문서 리스트) 튜플
        """
        if self.index.ntotal == 0:
            print("Vector store is empty. Please add documents first.")
            return [], []

        # 쿼리를 벡터로 변환
        query_vector = self.model.encode([query], convert_to_tensor=False)
        query_vector = np.array(query_vector).astype('float32')

        # FAISS 인덱스에서 검색
        distances, indices = self.index.search(query_vector, k)

        # 결과 반환
        results = [self.documents[i] for i in indices[0]]
        return distances[0].tolist(), results

    def save(self, index_path: str, docs_path: str):
        """
        FAISS 인덱스와 문서 목록을 파일에 저장합니다.
        :param index_path: FAISS 인덱스를 저장할 경로
        :param docs_path: 문서 목록을 저장할 경로 (pickle)
        """
        # 디렉토리가 없으면 생성
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        os.makedirs(os.path.dirname(docs_path), exist_ok=True)

        faiss.write_index(self.index, index_path)
        with open(docs_path, 'wb') as f:
            pickle.dump(self.documents, f)


        print(f"Documents saved to {docs_path}")

    @classmethod
    def load(cls, index_path: str, docs_path: str, model_name='jhgan/ko-sroberta-multitask'):
        """
        파일에서 FAISS 인덱스와 문서 목록을 불러옵니다.
        :param index_path: FAISS 인덱스 파일 경로
        :param docs_path: 문서 목록 파일 경로 (pickle)
        :param model_name: 사용할 SentenceTransformer 모델 이름
        :return: 로드된 VectorStore 인스턴스
        """
        if not os.path.exists(index_path) or not os.path.exists(docs_path):
            raise FileNotFoundError(f"Index file '{index_path}' or documents file '{docs_path}' not found.")

        index = faiss.read_index(index_path)
        with open(docs_path, 'rb') as f:
            documents = pickle.load(f)

        # 새로운 VectorStore 인스턴스 생성
        vector_store = cls(model_name=model_name, embedding_dim=index.d)
        vector_store.index = index
        vector_store.documents = documents
        print(f"Loaded {vector_store.index.ntotal} documents from {index_path} and {docs_path}")
        return vector_store

def main():
    from pathlib import Path

    # 1. 벡터 DB 및 파일 경로 초기화
    vector_store = VectorStore()
    
    # 프로젝트 루트 디렉토리(taxChatBot)를 기준으로 경로를 설정하여 안정성을 높입니다.
    project_root = Path(__file__).parent
    doc_path = project_root / 'data' / 'tax.docx'
    index_path = project_root / "db/faiss.index"
    docs_path = project_root / "db/faiss.docs"
    chunk_size = 500  # 텍스트를 나눌 청크(토큰) 크기 설정

    try:
        # 2. docx 파일에서 텍스트를 읽고 청킹하여 문서 리스트를 가져옵니다.
        documents = vector_store.load_docx(str(doc_path), chunk_size=chunk_size)
        
        if documents:
            # 3. 청킹된 문서들을 DB에 추가
            vector_store.add_documents(documents)
            
            # 4. 인덱스와 문서 저장
            vector_store.save(str(index_path), str(docs_path))
 
            # 5. 저장된 DB를 다시 로드하여 검색 테스트
            print("\n--- Testing Search Functionality ---")
            loaded_store = VectorStore.load(str(index_path), str(docs_path))
            query = "연봉 3500만원인 사람의 소득세는 얼마인가요?"
            distances, results = loaded_store.search(query, k=3)
 
            print(f"\n[Query] {query}")
            for i, (dist, doc) in enumerate(zip(distances, results)):
                print(f"\n--- Result {i+1} (Distance: {dist:.4f}) ---")
                print(doc.strip()[:300] + "...")
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}")
        print(f"Please check the file path '{doc_path}' and ensure it's a valid and supported file.")

if __name__ == "__main__":
    main()
    