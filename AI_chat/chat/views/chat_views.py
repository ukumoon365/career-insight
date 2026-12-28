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
        if os.path.exists(VECTORSTORE_PATH):
            embeddings = get_embeddings()

            # 저장된 FAISS 불러오기
            vectorstore = FAISS.load_local(
                VECTORSTORE_PATH,
                embeddings,
                allow_dangerous_deserialization=True
            )

            retriever = vectorstore.as_retriever(
                search_type="similarity", # 검색 방법 설정
                search_kwargs={"k": 10}, # 10개의 문서를 가져옴
            )
            # 프롬포트 설정
            prompt = ChatPromptTemplate.from_messages([
                ("system", 
                """
                친절한 AI, 다음 문서에 기반하여 사용자의 질문에 대해 사실만 답변, 마크업 사용해서 답변해줘
                문서 = {user_PDF}
                사용자 질문 = {user_input}
                    """
            )])

            chain = ({"user_PDF": retriever, "user_input": RunnablePassthrough()}
                    | prompt | llm | StrOutputParser()
            )
            response = chain.invoke(user_input)
        else:
            # 프롬포트 설정
            prompt = ChatPromptTemplate.from_messages(
                [("system", "친절한 AI, 답변을 하기 전에 사실 검증을 할 것, 사실이 확인된 진실된 답변만 할 것"), ("user", "{input}")]
            )
            # 프롬프트, 모델 입력, 출력 변환 chain
            chain = prompt | llm | StrOutputParser()
            response = chain.invoke({"input": user_input})

        return render_template("/chat_main.html", response=response, user_input=user_input)
    else:
        return render_template("chat_main.html", response=None)