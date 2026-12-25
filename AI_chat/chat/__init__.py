from flask import Flask

def create_app():
    app = Flask(__name__)

    # blueprint
    from .views import chat_views
    app.register_blueprint(chat_views.bp)
    return app