from .common_packages import *
import fitz
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from flask import current_app

# 무료 임베딩 (추후 유료 변경 예정)
from transformers import AutoTokenizer
from langchain_huggingface import HuggingFaceEmbeddings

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

            for page in pdf_doc:
                pdf_text += page.get_text()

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
            if not pdf_chunks:
                return render_template("PDF_upload.html")
            vector(pdf_chunks)
        else:
            pass

    return redirect(url_for('chat.chat'))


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