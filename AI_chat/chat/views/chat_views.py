from flask import Blueprint, request, render_template
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import GoogleGenerativeAI as gemini

load_dotenv()  # API키 호출

bp = Blueprint("chat", __name__, url_prefix="/")


@bp.route("/", methods=["GET", "POST"])
def chat():
    # LLM 모델 (무료 제미나이 / 추후 변경 예정)
    llm = gemini(model="gemini-3.1-flash-lite", temperature=0)

    # 프롬포트 설정
    prompt = ChatPromptTemplate.from_messages(
        [("system", "친절한 AI, 답변을 하기 전에 사실 검증을 할 것, 사실이 확인된 진실된 답변만 할 것"), ("user", "{input}")]
        
    )

    # AI의 답변을 텍스트로 변환
    output_parser = StrOutputParser()

    # 프롬프트, 모델 입력, 출력 변환 chain
    chain = prompt | llm | output_parser

    # 사용자 입력값
    user_input = request.form.get("input")

    if user_input:
        response = chain.invoke({"input": user_input})
        return render_template("/chat_main.html", response=response)
    else:
        return render_template("chat_main.html", response=None)