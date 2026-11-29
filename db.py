"""Database layer: stores predictions and the feedback users give about them.

Uses SQLAlchemy, so the same code runs on a local SQLite file (the default) or on a hosted
database such as PostgreSQL. To use a hosted database, set DATABASE_URL in the Streamlit secrets
(or as an environment variable). See .streamlit/secrets.toml.example.

Streamlit Community Cloud wipes local files on restart, so a SQLite file there is NOT permanent.
Use a hosted database for a deployed app.
"""

import datetime as dt
import io
import json
import os
import re
import uuid
import zipfile

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from sqlalchemy import (Boolean, Column, DateTime, Float, Integer, LargeBinary, MetaData, String, Table, Text,
                        create_engine, delete, func, insert, select, update)

import ui

DEFAULT_SQLITE = ui.ROOT / "data" / "app.db"
IMAGE_MAX_SIDE = 512     # saved photos are shrunk to this size, plenty for retraining a 224 pixel model
NOT_LISTED = "NOT_LISTED"
VERIFIED = ("confirmed", "corrected")

NOTICE_CROP = "Your inputs and the result are saved anonymously to help improve the model."
NOTICE_DISEASE = ("The result is saved anonymously to help improve the model. Your photo is saved only if you "
                  "tick the box under Help improve the model.")

metadata = MetaData()

crop_predictions = Table(
    "crop_predictions", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime, nullable=False),
    Column("session_id", String(36)),
    Column("nitrogen", Float),
    Column("phosphorus", Float),
    Column("potassium", Float),
    Column("temperature", Float),
    Column("humidity", Float),
    Column("ph", Float),
    Column("rainfall", Float),
    Column("predicted_crop", String(80)),
    Column("confidence", Float),
    Column("top5", Text),
    Column("model_tag", String(120)),
    Column("feedback_status", String(20)),     # confirmed or corrected, empty when no feedback
    Column("correct_crop", String(80)),
    Column("feedback_at", DateTime),
)

disease_predictions = Table(
    "disease_predictions", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime, nullable=False),
    Column("session_id", String(36)),
    Column("predicted_class", String(120)),
    Column("confidence", Float),
    Column("top3", Text),
    Column("model_tag", String(120)),
    Column("image_sha256", String(64)),
    Column("image_saved", Boolean, default=False),
    Column("image_blob", LargeBinary),
    Column("feedback_status", String(20)),
    Column("correct_class", String(120)),      # a class name, or NOT_LISTED
    Column("feedback_at", DateTime),
)

TABLES = {"crop_predictions": crop_predictions, "disease_predictions": disease_predictions}


# ==== connection
def get_secret(name, default=None):
    """Read a value from Streamlit secrets, then from environment variables."""
    try:
        value = st.secrets[name]
    except Exception:
        value = None
    if value in (None, ""):
        value = os.environ.get(name, default)
    return value


def database_url():
    url = get_secret("DATABASE_URL")
    if not url:
        DEFAULT_SQLITE.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{DEFAULT_SQLITE}"
    url = str(url)
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg2://" + url[len("postgresql://"):]
    return url


@st.cache_resource(show_spinner=False)
def get_engine():
    url = database_url()
    kwargs = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {"pool_pre_ping": True}
    engine = create_engine(url, **kwargs)
    metadata.create_all(engine)
    return engine


def safe(fn, *args, **kwargs):
    """Run a database call. On failure, remember the error and return None so the app keeps working."""
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        st.session_state["db_last_error"] = f"{type(e).__name__}: {e}"
        return None


def session_id():
    if "anon_session_id" not in st.session_state:
        st.session_state["anon_session_id"] = uuid.uuid4().hex
    return st.session_state["anon_session_id"]


def _now():
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


# ==== writing
def log_crop(values, res, model_tag=""):
    """values: dict with N, P, K, temperature, humidity, ph, rainfall. Returns the new record id."""
    row = dict(
        created_at=_now(), session_id=session_id(),
        nitrogen=float(values["N"]), phosphorus=float(values["P"]), potassium=float(values["K"]),
        temperature=float(values["temperature"]), humidity=float(values["humidity"]),
        ph=float(values["ph"]), rainfall=float(values["rainfall"]),
        predicted_crop=res["name"], confidence=float(res["confidence"]),
        top5=json.dumps([[c, round(p, 4)] for c, p in res["ranked"][:5]]), model_tag=model_tag,
    )
    with get_engine().begin() as conn:
        return int(conn.execute(insert(crop_predictions).values(**row)).inserted_primary_key[0])


def log_disease(ranked, image_sha256, model_tag=""):
    """ranked: [(class name, probability), ...] best first. Returns the new record id."""
    row = dict(
        created_at=_now(), session_id=session_id(),
        predicted_class=ranked[0][0], confidence=float(ranked[0][1]),
        top3=json.dumps([[c, round(p, 4)] for c, p in ranked[:3]]), model_tag=model_tag,
        image_sha256=image_sha256, image_saved=False,
    )
    with get_engine().begin() as conn:
        return int(conn.execute(insert(disease_predictions).values(**row)).inserted_primary_key[0])


def prepare_image(image_bytes):
    """Shrink a photo and re-encode it as JPEG so stored images stay small."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    img.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE))
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=85)
    return out.getvalue()


def save_crop_feedback(record_id, status, correct_crop=None):
    values = dict(feedback_status=status, correct_crop=correct_crop if status == "corrected" else None,
                  feedback_at=_now())
    with get_engine().begin() as conn:
        conn.execute(update(crop_predictions).where(crop_predictions.c.id == record_id).values(**values))
    return True


def save_disease_feedback(record_id, status, correct_class=None, image_bytes=None):
    values = dict(feedback_status=status, correct_class=correct_class if status == "corrected" else None,
                  feedback_at=_now())
    if image_bytes:
        values.update(image_saved=True, image_blob=prepare_image(image_bytes))
    with get_engine().begin() as conn:
        conn.execute(update(disease_predictions).where(disease_predictions.c.id == record_id).values(**values))
    return True


def delete_record(table_name, record_id):
    table = TABLES[table_name]
    with get_engine().begin() as conn:
        return conn.execute(delete(table).where(table.c.id == int(record_id))).rowcount


# ==== reading
def read_table(table_name):
    """All rows as a DataFrame, newest first. The photo bytes are left out."""
    table = TABLES[table_name]
    columns = [c for c in table.c if c.name != "image_blob"]
    with get_engine().connect() as conn:
        return pd.read_sql(select(*columns).order_by(table.c.id.desc()), conn)


def get_image(record_id):
    with get_engine().connect() as conn:
        return conn.execute(select(disease_predictions.c.image_blob)
                            .where(disease_predictions.c.id == int(record_id))).scalar()


def counts():
    out = {}
    with get_engine().connect() as conn:
        for name, table in TABLES.items():
            out[name] = conn.execute(select(func.count()).select_from(table)).scalar() or 0
    return out


def backend_info():
    engine = get_engine()
    url = engine.url
    info = {"type": engine.dialect.name, "location": url.render_as_string(hide_password=True)}
    if engine.dialect.name == "sqlite" and url.database and os.path.exists(url.database):
        info["file"] = url.database
        info["size_kb"] = round(os.path.getsize(url.database) / 1024, 1)
    return info


# ==== exports for retraining
def crop_training_frame(df):
    """Rows a human confirmed or corrected, with one final label per row."""
    cols = ["nitrogen", "phosphorus", "potassium", "temperature", "humidity", "ph", "rainfall"]
    d = df[df["feedback_status"].isin(VERIFIED)].copy()
    d["label"] = d["correct_crop"].where(d["feedback_status"] == "corrected", d["predicted_crop"])
    return d[["id", "created_at"] + cols + ["label", "feedback_status"]]


def disease_training_zip():
    """ZIP with images/<class name>/<id>.jpg and labels.csv for verified photos the user agreed to share."""
    table = disease_predictions
    with get_engine().connect() as conn:
        rows = conn.execute(
            select(table).where(table.c.image_saved.is_(True), table.c.feedback_status.in_(VERIFIED))
            .order_by(table.c.id)
        ).mappings().all()
    buf = io.BytesIO()
    labels = []
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for r in rows:
            label = r["correct_class"] if r["feedback_status"] == "corrected" else r["predicted_class"]
            folder = "_not_listed" if label == NOT_LISTED else re.sub(r"[^\w.\-]", "_", label)
            path = f"images/{folder}/{r['id']}.jpg"
            z.writestr(path, r["image_blob"])
            labels.append({"file": path, "label": label, "model_predicted": r["predicted_class"],
                           "model_confidence": r["confidence"], "feedback_status": r["feedback_status"],
                           "created_at": r["created_at"]})
        z.writestr("labels.csv", pd.DataFrame(labels).to_csv(index=False))
    return buf.getvalue(), len(rows)
