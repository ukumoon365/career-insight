from .common_packages import *
import fitz
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI as image_gemini
import base64
import os

# 무료 임베딩 (추후 유료 변경 예정)
from transformers import AutoTokenizer

bp = Blueprint("upload", __name__, url_prefix="/")

@bp.route("/chat/upload", methods=["GET", "POST"])
def pdf():
    if request.method == "POST":
        pdf_file = request.files.get("pdf")
        
        if pdf_file:
            pdf_text = ""
            pdf_doc = fitz.open(
                stream=pdf_file.read(),
                filetype= "pdf"
            )

            for i, page in enumerate(pdf_doc, 1):
                page_text = page.get_text()

                # PDF Text 인식 실패 시 이미지 인식
                if not page_text.strip():    
                    page_text = analyze_image(page)

                pdf_text += page_text + "\n"
                print(f"PDF {i}페이지 분석 완료")

            tokenizer = get_tokenizer()

            # 청크 분할
            text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=0,
            length_function=lambda text: len(
                tokenizer.encode(
                    text,
                    add_special_tokens=False
                )
            )
        )
            pdf_chunks = text_splitter.split_text(pdf_text)
            vector(pdf_chunks)
        # PDF 처리
        return redirect(url_for('chat.chat'))

    # GET 요청 또는 pdf_file이 없는 경우
    return render_template('PDF_upload.html')


def vector(pdf_chunks):
    VECTORSTORE_PATH = "vectorstore" # 현재 작업 디렉터리 기준으로 경로 설정
    embeddings = get_embeddings()

    if os.path.exists(VECTORSTORE_PATH):    # os.path.exists 해당 경로에 폴더가 있는지 확인
        vectorstore = FAISS.load_local(
            VECTORSTORE_PATH,
            embeddings,
            allow_dangerous_deserialization=True # 역직렬화 허용
            # 역직렬화: 파일 → Python 객체
            # 직렬화: 객체 → 파일로 저장
        )
        vectorstore.add_texts(pdf_chunks)

    else:
        vectorstore = FAISS.from_texts(
            pdf_chunks,
            embeddings
        )

    vectorstore.save_local(VECTORSTORE_PATH)

def get_tokenizer():
    return AutoTokenizer.from_pretrained("BAAI/bge-m3")

def analyze_image(page):

    llm = image_gemini(model="gemini-3.1-flash-lite", temperature=0)

    # PDF 페이지를 이미지로 변환
    pix = page.get_pixmap(dpi=400)
    image_bytes = pix.tobytes("png")
    

    # Base64 인코딩
    image_base64 = base64.b64encode(
        image_bytes
    ).decode("utf-8")

    # 경로 지정
    url = f"data:image/png;base64,{image_base64}"

    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": """
                문서의 내용을 분석.
                표 구조를 유지
                원문 내용을 최대한 보존할 것
                읽을 수 없는 부분은 추측하지 않을 것
                """
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": url
                }
            }
        ]
    )
    
    response = llm.invoke([message])

    # 추출 내용 확인용
    print(response)
    print("이미지 분석 완료")

    return str(response.content)

