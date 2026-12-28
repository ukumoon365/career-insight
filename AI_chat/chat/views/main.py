from flask import Blueprint, redirect, url_for, request
from langchain_community.vectorstores import FAISS

bp = Blueprint("main", __name__, url_prefix="/")

@bp.route('/')
def move_chat():
    return redirect(url_for('chat.chat'))

