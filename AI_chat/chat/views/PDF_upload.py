from .common_packages import *
import fitz
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import easyocr # OCR

# 무료 임베딩 (추후 유료 변경 예정)
from transformers import AutoTokenizer

bp = Blueprint("upload", __name__, url_prefix="/")

@bp.route("/chat/upload", methods=["GET", "POST"])
def pdf():
    reader = easyocr.Reader(['ko', 'en'], gpu=True) # OCR 모델 초기화
    if request.method == "POST":
        pdf_file = request.files.get("pdf")
    
        if pdf_file:
            pdf_text = ""
            pdf_doc = fitz.open(
                stream=pdf_file.read(),
                filetype= "pdf"
            )

            for page in pdf_doc:
                page_text = page.get_text()
                pdf_text += page_text


                # 이거 뭐가 문제가 많음 수정할 것
                if not page_text.strip():    # pdf 인식 못하면 ocr 실행
                    # pdf -> image
                    image = page.get_pixmap(dpi=400) # dpi = 해상도 설정

                    # image -> byte
                    image_bytes = image.tobytes("png")

                    ocr = reader.readtext(
                        image_bytes,
                        detail=0, # 글자만 반환
                        paragraph=False, # 문단 단위로 합치지 않음
                        decoder='beamsearch', # 여러 인식 후보 탐색
                        beamWidth=5, # 후보 탐색 폭
                        canvas_size=4000, # 이미지 처리 크기
                        mag_ratio=1.5, # 확대 비율
                        contrast_ths=0.1, # 대비 보정 판단 
                        adjust_contrast=0.5 # 대비 보정 강도
                    )
                    print(f"OCR  한페이지 완료")

                    page_text = "\n".join(ocr)

                pdf_text += page_text + "\n"

            pdf_doc.close() # PDF 자원 해제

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
        if pdf_file:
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

    vectorstore.save_local(VECTORSTORE_PATH) # 지정 경로에 저장

def get_tokenizer():
    return AutoTokenizer.from_pretrained("BAAI/bge-m3")

