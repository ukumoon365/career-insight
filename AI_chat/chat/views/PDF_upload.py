from .common_packages import *
import fitz
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from paddleocr import PaddleOCR # OCR
import numpy

# 무료 임베딩 (추후 유료 변경 예정)
from transformers import AutoTokenizer

bp = Blueprint("upload", __name__, url_prefix="/")
ocr_engine = None # ocr 중복 초기화 방지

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
            reader = get_ocr(ocr_engine)  # ocr 모델 초기화

            for i, page in enumerate(pdf_doc, 1):
                page_text = page.get_text()

                # PDF 텍스트 인식 실패시
                if not page_text.strip():    # pdf 인식 못하면 ocr 실행

                    # pdf -> image
                    pixmap = page.get_pixmap(dpi=400) # dpi = 해상도 설정

                    # image -> numpy 배열
                    image = numpy.frombuffer(
                            pixmap.samples,
                            dtype=numpy.uint8
                        ).reshape(pixmap.height, pixmap.width, pixmap.n)

                    result = reader.predict(image) # ocr 실행

                    extracted_text = [] # ocr 결과 리스트

                    for res in result:

                        res_data = res.json["res"]

                        rec_texts = res_data.get(
                            "rec_texts",
                            []
                        )

                        extracted_text.extend(rec_texts)

                    page_text = "\n".join(extracted_text)
                    
                    print(f"OCR  {i}페이지 완료")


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


def vector(pdf_chunks,filename):
    VECTORSTORE_PATH = "vectorstore" # 현재 작업 디렉터리 기준으로 경로 설정
    embeddings = get_embeddings()

    metadatas = [
        {"filename": filename}
        for _ in pdf_chunks
    ]

    if os.path.exists(VECTORSTORE_PATH):    # os.path.exists 해당 경로에 폴더가 있는지 확인
        vectorstore = FAISS.load_local(
            VECTORSTORE_PATH,
            embeddings,
            allow_dangerous_deserialization=True # 역직렬화 허용
            # 역직렬화: 파일 → Python 객체
            # 직렬화: 객체 → 파일로 저장
        )
        vectorstore.add_texts(pdf_chunks, metadatas)

    else:
        vectorstore = FAISS.from_texts(
            pdf_chunks,
            embeddings,
            metadatas
        )

    vectorstore.save_local(VECTORSTORE_PATH) # 지정 경로에 저장

def get_tokenizer():
    return AutoTokenizer.from_pretrained("BAAI/bge-m3")


# ocr 모델 초기화
def get_ocr(ocr_engine):
    if ocr_engine is None:
        ocr_engine = PaddleOCR(
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="korean_PP-OCRv5_mobile_rec",
            device="gpu:0"
        )
        return ocr_engine

