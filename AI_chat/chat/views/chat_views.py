from .common_packages import *
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS
import os


bp = Blueprint("chat", __name__, url_prefix="/")


@bp.route("/chat", methods=["GET", "POST"])
def chat():
    # LLM 모델 (무료 제미나이 / 추후 변경 예정)
    llm = gemini(model="gemini-3.1-flash-lite", temperature=0)
    VECTORSTORE_PATH = 'vectorstore'

    # 사용자 입력값
    user_input = request.form.get("input")

    if user_input:
        # os.path.exists 해당 경로에 폴더 존재 유무 확인 
        if os.path.exists(VECTORSTORE_PATH):
            embeddings = get_embeddings()
            # 벡터 DB 불러오기
            vectorstore = FAISS.load_local(
                VECTORSTORE_PATH,
                embeddings,
                allow_dangerous_deserialization=True # 역직렬화 허용
                # 역직렬화: 파일 → Python 객체
                # 직렬화: 객체 → 파일로 저장
            )

            # 벡터 DB 설정
            retriever = vectorstore.as_retriever(
                search_type="similarity", # 검색 방법 설정
                search_kwargs={"k": 10}, # 10개의 문서를 가져옴
            )
            
            # 프롬포트 설정
            prompt = ChatPromptTemplate.from_messages([
                ("system", 
                """
                친절한 AI, 다음 문서에 기반하여 사용자의 질문에 대해 사실만 문장을 정리해서 가독성 높게 답변 해줄 것, 
                문서에 관련 지식이 없다면 문서에 지식이 없음을 말하고 일반적인 답변을 할 것
                문서 = {user_PDF}
                사용자 질문 = {user_input}
                    """
            )])

            chain = ({"user_PDF": retriever, "user_input": RunnablePassthrough()}
                    | prompt | llm | StrOutputParser()
            )
            response = chain.invoke(user_input)

        else:   # PDF가 없다면 일반 QnA
            # 프롬포트 설정
            prompt = ChatPromptTemplate.from_messages(
                [("system", "친절한 AI, 답변을 하기 전에 사실 검증을 할 것, 사실이 확인된 진실된 답변만 할 것"), ("user", "{input}")])
            # 프롬프트, 모델 입력, 출력 변환 chain
            chain = prompt | llm | StrOutputParser()
            response = chain.invoke({"input": user_input})

        return render_template("/chat_main.html", response=response, user_input=user_input)
    else:
        return render_template("chat_main.html", response=None)