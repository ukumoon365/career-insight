from flask import Flask

def create_app():
    app = Flask(__name__)

    # blueprint
    from .views import main, chat_views, PDF_upload
    app.register_blueprint(main.bp)
    app.register_blueprint(chat_views.bp)
    app.register_blueprint(PDF_upload.bp)

    return app