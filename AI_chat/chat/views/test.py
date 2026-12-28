# 벡터 스토어 내용 확인 코드

from langchain_community.vectorstores import FAISS
from common_packages import *
import os
embeddings = get_embeddings()

VECTORSTORE_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "vectorstore")
)
vectorstore = FAISS.load_local(
                VECTORSTORE_PATH,
                embeddings,
                allow_dangerous_deserialization=True # 역직렬화 허용
                # 역직렬화: 파일 → Python 객체
                # 직렬화: 객체 → 파일로 저장
            )


for doc_id, document in vectorstore.docstore._dict.items():
    print("ID:", doc_id)
    print("내용:", document.page_content)
    print("메타데이터:", document.metadata)
    print("-" * 50)