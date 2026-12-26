import argparse
import math
from time import perf_counter
import os
import sqlite3
from logging.config import dictConfig

from flask import Flask, render_template, request

dictConfig(
    {
        "version": 1,
        "formatters": {
            "default": {
                "format": "[%(asctime)s] %(levelname)s in %(module)s: %(message)s",
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
                "formatter": "default",
            },
            "file": {
                "class": "logging.FileHandler",
                "filename": "service/flask.log",
                "encoding": "utf-8",
                "formatter": "default",
            },
        },
        "root": {"level": "DEBUG", "handlers": ["console", "file"]},
    }
)

app = Flask(__name__)

import dotenv
config = {
    **dotenv.dotenv_values('.env.example'),
    **{k: v for k, v in dotenv.dotenv_values('.env').items() if v is not None},
}

from flask_cors import CORS
cors = CORS(app, resources={r"/api/*": {"origins": config.get("ORIGIN", "http://localhost:5500")}})

from flask_httpauth import HTTPTokenAuth
auth = HTTPTokenAuth(scheme='Bearer')
tokens = {config['APP_TOKEN']: "user1"}


@auth.verify_token
def verify_token(token):
    if token in tokens:
        return tokens[token]


try:
    from . import predict as prediction_models
except ImportError:
    import predict as prediction_models

# RAG-чат не должен ломать сервис, если haystack/ollama не установлены
try:
    try:
        from . import llm_chat
    except ImportError:
        import llm_chat
    LLM_IMPORT_ERROR = None
except ImportError as exc:
    llm_chat = None
    LLM_IMPORT_ERROR = str(exc)

# Значения из .env(.example) доступны llm_chat через переменные окружения
for _key in ("OLLAMA_URL", "OLLAMA_EMBED_MODEL", "OLLAMA_LLM_MODEL", "LISTINGS_DB_PATH", "RAG_TOP_K"):
    if config.get(_key):
        os.environ[_key] = config[_key]

MODEL_NAME = config.get("MODEL_NAME", "baseline_const")
if __package__:
    from . import monitoring
else:
    import monitoring

DB_PATH = os.getenv("PREDICTIONS_DB", "service/predictions.db")

app.config["model_name"] = MODEL_NAME
app.config["predictor"] = None


def init_db():
    monitoring.init_db(DB_PATH)


def get_dashboard_data(limit=100, **filters):
    return monitoring.dashboard_data(DB_PATH, limit=limit, **filters)


init_db()


@app.route("/")
def index():
    return render_template("index.html")


def parse_features(data):
    try:
        if any(isinstance(v, bool) for v in data.values()):
            raise ValueError
        area = float(data["area"])
        rooms, floors, floor = (int(str(data[k])) for k in ("rooms", "total_floors", "floor"))
    except (ValueError, KeyError, TypeError, OverflowError):
        raise ValueError("Укажите площадь, число комнат, этаж и этажность дома.") from None
    if not math.isfinite(area) or area <= 0:
        raise ValueError("Площадь должна быть положительным числом.")
    if rooms < 0:
        raise ValueError("Число комнат не может быть отрицательным.")
    if not 1 <= floor <= floors:
        raise ValueError("Этаж должен быть от 1 до числа этажей в доме.")
    return {
        "total_meters": area, "floors_count": floors,
        "rooms_1": rooms == 1, "rooms_2": rooms == 2, "rooms_3": rooms >= 3,
        "first_floor": floor == 1, "last_floor": floor == floors,
    }


@app.route("/api/numbers", methods=["POST"])
@auth.login_required
def process_numbers():
    start = perf_counter()
    payload = request.get_json(silent=True)
    fields = ("area", "rooms", "floor", "total_floors")
    data = {k: payload[k] for k in fields if k in payload} if isinstance(payload, dict) else {}
    features = price = error = None
    code = 200
    model = app.config["model_name"]
    try:
        features = parse_features(data)
    except ValueError as exc:
        error, code = str(exc), 400
    else:
        try:
            if app.config["predictor"] is None:
                app.config["predictor"] = prediction_models.get_predictor(model)
            row = [features[name] for name in prediction_models.FEATURES]
            result = int(app.config["predictor"]([row])[0])
            if not 0 < result < 2**63:
                raise ValueError("Цена вне допустимого диапазона")
            price = result
        except NotImplementedError:
            error, code = "Модель не реализована.", 501
        except Exception:
            app.logger.exception("Ошибка прогноза")
            error, code = "Не удалось получить прогноз модели.", 500

    duration = (perf_counter() - start) * 1000
    version = getattr(app.config["predictor"], "version", None)
    try:
        monitoring.record(DB_PATH, model, version, data, features, price, error, code, duration)
    except sqlite3.Error:
        app.logger.exception("Не удалось записать запрос в SQLite")
    if error:
        return {"status": "error", "data": error}, code
    return {"status": "success", "data": price}


@app.route("/api/chat", methods=["POST"])
@auth.login_required
def chat():
    """RAG-чат: подбор квартир по описанию объявлений (Ollama + Haystack)."""
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return {"status": "error", "data": "Ожидается объект JSON."}, 400
    question = data.get("question") or data.get("message") or ""
    if not isinstance(question, str) or len(question) > 1000:
        return {"status": "error", "data": "Вопрос должен быть строкой до 1000 символов."}, 400
    question = question.strip()

    if not question:
        return {"status": "error", "data": "Пустой вопрос"}, 400
    if llm_chat is None:
        return {"status": "error", "data": f"RAG-модуль недоступен: {LLM_IMPORT_ERROR}"}, 503

    try:
        result = llm_chat.ask(question)
    except llm_chat.ChatError as exc:
        app.logger.warning(f"Chat error: {exc}")
        return {"status": "error", "data": str(exc)}, 503
    except Exception as exc:
        app.logger.exception("Chat failed")
        return {"status": "error", "data": f"Ошибка чата: {exc}"}, 500

    app.logger.info(f"Chat question: {question} | docs: {len(result['documents'])}")
    return {"status": "success", "data": result}


@app.route("/dashboard")
def dashboard():
    filters = {name: request.args.get(name, "") for name in ("model", "status", "period")}
    records, stats = get_dashboard_data(limit=20, page=request.args.get("page", 1, type=int), **filters)
    return render_template(
        "dash.html", records=records, stats=stats, filters=filters,
        active_model=app.config["model_name"], version=getattr(app.config["predictor"], "version", None),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        help="Имя модели из service/predict.py или путь к сохранённой .pkl модели",
        default=MODEL_NAME,
    )
    args = parser.parse_args()

    app.config["model_name"] = args.model
    app.config["predictor"] = prediction_models.get_predictor(args.model)
    app.logger.info(f"Use model: {args.model}")
    app.run(debug=True, port=5500)
