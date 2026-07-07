from __future__ import annotations

import base64
import html
import io
import json
import os
import pathlib
import re
import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

from mood_recommender import ArtRecommenderChroma, DEFAULT_COLLECTION_NAME, Recommendation


APP_DIR = Path(__file__).resolve().parent
RAG_CONFIG_PATH = APP_DIR / "config.txt"
DEFAULT_CHROMA_DIRECTORY = APP_DIR / "chroma_store"
DEFAULT_CHROMA_DB_DIRECTORY = APP_DIR / "chroma_db"
DEFAULT_TEXT_CHROMA_DIRECTORY = DEFAULT_CHROMA_DB_DIRECTORY / "text_index"
DEFAULT_IMAGE_CHROMA_DIRECTORY = DEFAULT_CHROMA_DB_DIRECTORY / "image_index"
DEFAULT_RAG_MODEL_DIRECTORY = DEFAULT_TEXT_CHROMA_DIRECTORY
RUNTIME_CACHE_DIRECTORY = Path(
    os.environ.get("CURATIO_CACHE_DIR", str(Path(tempfile.gettempdir()) / "curatio"))
)
RUNTIME_IMAGE_CHROMA_DIRECTORY = RUNTIME_CACHE_DIRECTORY / "chroma_db" / "image_index"
MUSEUM_RAG_COLLECTION_CANDIDATES = ("museum_art_text", "langchain", "museum_art", "museum_rag")
MUSEUM_RAG_EMBEDDING_MODEL = "sentence-transformers/distiluse-base-multilingual-cased-v2"
IMAGE_RAG_COLLECTION_NAME = "museum_art_image"
IMAGE_RAG_EMBEDDING_MODEL = "sentence-transformers/clip-ViT-B-32"
MUSEUM_RAG_CONTEXT_MAX_CHARS = 2400
IMAGE_RAG_CONTEXT_MAX_CHARS = 2400
EXTERNAL_SEARCH_CONTEXT_MAX_CHARS = 1600
EXTERNAL_SEARCH_USER_AGENT = "Mozilla/5.0 Curatio/1.0"
CHROMA_COLLECTION_NAME = DEFAULT_COLLECTION_NAME
MODEL_DIR = APP_DIR / "model"
MODEL_CANDIDATES = [
    MODEL_DIR / "artClassifier_model.keras",
    MODEL_DIR / "ResNet50_Final_Classifier.keras",
    MODEL_DIR / "ResNet50_best.keras",
]

CLASSIFIER_CLASS_NAMES = [
    "Art_Nouveau",
    "Baroque",
    "Japanese_Art",
    "Realism",
    "Western_Medieval",
]

SEARCH_CLASS_NAMES = [
    *CLASSIFIER_CLASS_NAMES,
    "Academic_Art",
    "Expressionism",
    "Neoclassicism",
    "Primitivism",
    "Renaissance",
    "Rococo",
    "Romanticism",
    "Symbolism"
]

CLASS_NAMES = SEARCH_CLASS_NAMES

CLASS_LABELS_KO = {
    "Art_Nouveau": "아르누보",
    "Baroque": "바로크",
    "Japanese_Art": "일본 미술",
    "Realism": "현실주의",
    "Western_Medieval": "서양 중세 미술",
    "Academic_Art" : "아카데미즘",
    "Expressionism" : "인상주의",
    "Neoclassicism" : "신고전주의",
    "Primitivism" : "원시주의",
    "Renaissance" : "르네상스",
    "Rococo" : "로코코",
    "Romanticism" : "낭만주의",
    "Symbolism" : "상징주의"
}

CLASS_DESCRIPTIONS = {
    "Art_Nouveau": "식물적 곡선, 장식적 패턴, 포스터풍 구성이 자주 나타납니다.",
    "Baroque": "극적인 명암, 역동적인 구도, 종교적/궁정적 장면이 특징입니다.",
    "Japanese_Art": "평면적 색면, 간결한 선, 목판화적 구도와 여백이 두드러집니다.",
    "Realism": "일상적 소재와 관찰 중심의 사실적 묘사가 강합니다.",
    "Western_Medieval": "종교 도상, 평면적 표현, 금색 배경과 상징적 구성이 자주 보입니다.",
}

IMAGE_SIZE = (224, 224)


def apply_custom_css() -> None:
    st.markdown(
        """
        <style>
            :root {
                --gallery-ink: #f6ead3;
                --gallery-muted: #c8bba3;
                --gallery-wall: #263231;
                --gallery-wall-deep: #151b1b;
                --gallery-slate: #354342;
                --gallery-velvet: #6f1724;
                --gallery-velvet-deep: #3c0e17;
                --gallery-cream: #efe3cd;
                --gallery-wainscot: #ded3c1;
                --gallery-gold: #c8a15a;
                --gallery-gold-dark: #7c5924;
                --gallery-bronze: #9b6b34;
                --gallery-line: rgba(200, 161, 90, 0.32);
                --gallery-shadow: rgba(6, 8, 8, 0.62);
            }

            .stApp {
                color: var(--gallery-ink);
                background: linear-gradient(180deg, #111616 0%, var(--gallery-wall) 100%);
                background-attachment: fixed;
                font-family: Inter, "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
            }

            [data-testid="stHeader"] {
                background: linear-gradient(180deg, rgba(13, 16, 16, 0.88), rgba(13, 16, 16, 0.58));
                border-bottom: 1px solid rgba(200, 161, 90, 0.26);
                backdrop-filter: blur(10px);
            }

            [data-testid="stToolbar"] {
                color: var(--gallery-gold);
            }

            .block-container {
                max-width: 1180px;
                padding-top: 3.2rem;
                padding-bottom: 4rem;
                background: transparent;
            }

            h1, h2, h3, [data-testid="stMarkdownContainer"] h1,
            [data-testid="stMarkdownContainer"] h2,
            [data-testid="stMarkdownContainer"] h3 {
                color: var(--gallery-cream);
                font-family: Inter, "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
                font-weight: 650;
                letter-spacing: 0;
            }

            h1 {
                display: inline-block;
                margin-bottom: 1.6rem;
                padding: 0 0 0.7rem;
                border-bottom: 1px solid rgba(200, 161, 90, 0.58);
                text-shadow: none;
            }

            h2, h3 {
                border-left: 4px solid var(--gallery-gold);
                padding-left: 0.85rem;
            }

            .curatio-subtitle {
                color: rgba(239, 227, 205, 0.72);
                font-size: 16px;
                font-weight: 500;
                line-height: 1.45;
                margin: -0.8rem 0 1.2rem;
                padding-left: 10px;
            }

            p, label, span, div {
                letter-spacing: 0;
            }

            p, label, [data-testid="stMarkdownContainer"],
            [data-testid="stMarkdownContainer"] p {
                color: var(--gallery-ink);
            }

            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, var(--gallery-velvet), var(--gallery-velvet-deep));
                border-right: 1px solid rgba(200, 161, 90, 0.38);
                box-shadow: 8px 0 28px rgba(0, 0, 0, 0.20);
            }

            [data-testid="stSidebar"] * {
                color: #fff0d3 !important;
            }

            [data-testid="stSidebar"] h2,
            [data-testid="stSidebar"] h3 {
                border-left: 0;
                border-bottom: 1px solid rgba(227, 190, 112, 0.62);
                padding-left: 0;
                padding-bottom: 0.45rem;
            }

            [data-testid="stSidebar"] code {
                color: #ffe2a6 !important;
                background: rgba(18, 9, 8, 0.35);
                border: 1px solid rgba(227, 190, 112, 0.38);
                border-radius: 4px;
            }

            [data-testid="stFileUploader"] {
                background: rgba(239, 227, 205, 0.96);
                border: 1px solid rgba(200, 161, 90, 0.34);
                border-radius: 8px;
                padding: 1rem 1rem 0.75rem;
                box-shadow: 0 14px 32px rgba(0, 0, 0, 0.18);
            }

            [data-testid="stFileUploader"] * {
                color: #2c2119 !important;
            }

            [data-testid="stFileUploader"] [data-testid="stWidgetLabel"] p,
            [data-testid="stFileUploader"] label p {
                font-size: calc(1rem + 2pt) !important;
                font-weight: 700 !important;
                line-height: 1.35;
            }

            [data-testid="stFileUploader"] section {
                background: rgba(250, 244, 232, 0.82);
                border: 1px dashed rgba(124, 89, 36, 0.52);
                border-radius: 8px;
            }

            .stButton button,
            [data-testid="stFileUploader"] button {
                color: #fff !important;
                background: var(--gallery-velvet);
                border: 1px solid rgba(231, 195, 116, 0.48);
                border-radius: 6px;
                box-shadow: none;
                font-family: Inter, "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
                font-weight: 700;
            }

            .stButton button *,
            [data-testid="stFileUploader"] button * {
                color: #fff !important;
                font-weight: 700 !important;
            }

            .stButton button:hover,
            [data-testid="stFileUploader"] button:hover {
                color: #fff !important;
                border-color: #f0c979;
                background: #7f2030;
            }

            [data-testid="stImage"] img {
                background: #111616;
                border: 1px solid rgba(200, 161, 90, 0.55);
                border-radius: 8px;
                box-shadow: 0 18px 42px rgba(0, 0, 0, 0.34);
            }

            [data-testid="stImageCaption"] {
                color: var(--gallery-muted);
                font-style: italic;
            }

            [data-testid="stMetric"] {
                background: rgba(24, 31, 31, 0.86);
                border: 1px solid rgba(200, 161, 90, 0.32);
                border-radius: 8px;
                padding: 1rem 1.1rem;
                box-shadow: 0 14px 32px rgba(0, 0, 0, 0.22);
            }

            [data-testid="stMetricLabel"] {
                color: #f2d9ae;
            }

            [data-testid="stMetricValue"] {
                color: #ffe2a6;
                font-family: Inter, "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
                font-weight: 700;
            }

            [data-testid="stDataFrame"] {
                border: 1px solid rgba(200, 161, 90, 0.38);
                border-radius: 8px;
                box-sizing: border-box;
                box-shadow: 0 14px 32px rgba(0, 0, 0, 0.18);
                max-width: 100%;
                overflow: hidden;
                width: 100%;
            }

            [data-testid="stDataFrame"] > div,
            [data-testid="stDataFrame"] [data-testid="stDataFrameResizable"] {
                box-sizing: border-box;
                max-width: 100% !important;
                width: 100% !important;
            }

            [data-testid="stAlert"] {
                background: rgba(239, 227, 205, 0.96);
                border: 1px solid rgba(200, 161, 90, 0.44);
                border-left: 4px solid var(--gallery-gold);
                color: #2c2119;
            }

            [data-testid="stAlert"] * {
                color: #2c2119 !important;
            }

            [data-testid="stCaptionContainer"] {
                color: var(--gallery-muted);
                font-style: italic;
            }

            [data-testid="stVegaLiteChart"] {
                background: transparent;
                border: 0;
                border-radius: 8px;
                box-shadow: none;
                box-sizing: border-box;
                max-width: 100%;
                overflow: hidden;
                padding: 0;
                width: 100%;
            }

            [data-testid="stVegaLiteChart"] > div,
            [data-testid="stVegaLiteChart"] canvas,
            [data-testid="stVegaLiteChart"] svg {
                box-sizing: border-box;
                max-width: 100% !important;
            }

            .curatio-image-search-note {
                background: rgba(239, 227, 205, 0.92);
                border: 1px solid rgba(200, 161, 90, 0.72);
                border-left: 4px solid var(--gallery-gold);
                color: #2c2119;
                font-size: 18px;
                line-height: 1.55;
                margin-top: 1rem;
                padding: 1rem 1.15rem;
            }

            .curatio-panel-title {
                align-items: center;
                color: var(--gallery-cream);
                display: flex;
                font-size: 17px;
                font-weight: 700;
                gap: 0.45rem;
                margin: 0 0 0.65rem;
            }

            .curatio-model-badge {
                background: #f5f6ff;
                border-radius: 5px;
                color: #3571ff;
                display: inline-block;
                font-weight: 500;
                line-height: 1;
                padding: 0.1rem 0.22rem;
                text-decoration: underline;
            }

            .curatio-description-shell {
                background: rgba(23, 31, 31, 0.82);
                border: 1px solid rgba(200, 161, 90, 0.52);
                border-radius: 8px;
                box-shadow: 0 18px 42px rgba(0, 0, 0, 0.28);
                padding: 1rem;
            }

            .curatio-search-layout {
                background: rgba(33, 47, 45, 0.46);
                margin-top: 0.9rem;
                padding: 0.75rem;
            }

            .curatio-image-search-title {
                border-left: 0;
                color: var(--gallery-cream);
                font-size: 30px;
                font-weight: 700;
                margin: 1.35rem 0 1rem;
                padding-left: 0;
            }

            .curatio-mood-search-title {
                border-left: 4px solid var(--gallery-gold);
                color: var(--gallery-cream);
                font-size: 34px;
                font-weight: 700;
                line-height: 1.2;
                margin: 1.35rem 0 0.9rem;
                padding-left: 0.85rem;
            }

            .curatio-section-head {
                align-items: end;
                display: flex;
                gap: 1rem;
                justify-content: space-between;
                margin: 2.6rem 0 1.1rem;
            }

            .curatio-section-head h3 {
                border-left: 4px solid var(--gallery-gold);
                margin: 0;
                padding-left: 0.85rem;
            }

            .curatio-rec-card {
                color: var(--gallery-ink);
                display: block;
                margin-bottom: 2rem;
                text-align: center;
                text-decoration: none;
            }

            .curatio-rec-card button {
                appearance: none;
                background: transparent;
                border: 0;
                color: inherit;
                cursor: default;
                display: block;
                font: inherit;
                padding: 0;
                text-align: center;
                width: 100%;
            }

            .curatio-rec-card img {
                aspect-ratio: 1.45 / 1;
                background: #111616;
                border: 1px solid rgba(200, 161, 90, 0.46);
                box-shadow: 0 16px 34px rgba(0, 0, 0, 0.30);
                display: block;
                object-fit: cover;
                width: 100%;
            }

            .curatio-rec-card:hover img {
                border-color: rgba(245, 205, 123, 0.95);
                filter: brightness(1.08);
            }

            .curatio-rec-style {
                color: rgba(246, 234, 211, 0.92);
                font-size: 18px;
                font-weight: 650;
                line-height: 1.25;
                margin-top: 0.55rem;
            }

            .curatio-rec-style span {
                color: rgba(246, 234, 211, 0.78);
                display: block;
                font-size: 16px;
                font-weight: 600;
            }

            div[data-testid="stNumberInput"] {
                max-width: 130px;
            }

            div[role="dialog"] {
                background: #263432 !important;
                border: 2px solid rgba(200, 161, 90, 0.62) !important;
                border-radius: 18px !important;
                box-shadow: 0 34px 90px rgba(0, 0, 0, 0.70) !important;
                color: var(--gallery-ink) !important;
            }

            div[role="dialog"] [data-testid="stImage"] img {
                border-radius: 0;
                max-height: 420px;
                object-fit: contain;
            }

            div[role="dialog"] textarea,
            .curatio-description-shell textarea {
                background: #d8d8d8 !important;
                color: #050505 !important;
                font-size: 17px !important;
                font-weight: 650 !important;
                line-height: 1.52 !important;
            }

            div[role="dialog"] [data-testid="stVerticalBlock"] {
                gap: 0.85rem;
            }

            hr {
                border-color: var(--gallery-line);
            }

            ::selection {
                color: #fff3d8;
                background: var(--gallery-velvet);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@tf.keras.utils.register_keras_serializable(package="ArtClassifier")
def resnet50_preprocess_input_layer(x):
    return tf.keras.applications.resnet50.preprocess_input(x)


def find_model_path() -> Path:
    for model_path in MODEL_CANDIDATES:
        if model_path.exists():
            return model_path
    candidate_names = "\n".join(f"- {path}" for path in MODEL_CANDIDATES)
    raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다.\n{candidate_names}")


def get_model_custom_objects() -> dict[str, object]:
    preprocess_input = tf.keras.applications.resnet50.preprocess_input
    custom_objects = {
        "ArtClassifier>resnet50_preprocess_input_layer": resnet50_preprocess_input_layer,
        "resnet50_preprocess_input_layer": resnet50_preprocess_input_layer,
        "preprocess_input": preprocess_input,
        "function": preprocess_input,
    }
    tf.keras.utils.get_custom_objects().update(custom_objects)
    return custom_objects


def patch_dense_quantization_config() -> None:
    if getattr(tf.keras.layers.Dense, "_art_classifier_quantization_patch", False):
        return

    original_from_config = tf.keras.layers.Dense.from_config

    @classmethod
    def from_config_without_quantization(cls, config):
        config = dict(config)
        config.pop("quantization_config", None)
        return original_from_config(config)

    tf.keras.layers.Dense.from_config = from_config_without_quantization
    tf.keras.layers.Dense._art_classifier_quantization_patch = True


@st.cache_resource(show_spinner="모델을 불러오는 중입니다...")
def load_model(model_path_text: str) -> tf.keras.Model:
    model_path = Path(model_path_text)
    patch_dense_quantization_config()
    custom_objects = get_model_custom_objects()

    try:
        return tf.keras.models.load_model(
            model_path,
            custom_objects=custom_objects,
            compile=False,
            safe_mode=False,
        )
    except TypeError:
        return tf.keras.models.load_model(
            model_path,
            custom_objects=custom_objects,
            compile=False,
        )
        
     

# 메인 페이지
def main() -> None:
    st.set_page_config(
        page_title="Curatio : 회화 검색, 추천, 큐레이션 사이트",
        layout="wide",
    )
    apply_custom_css()

    try:
        model_path = find_model_path()
        model = load_model(str(model_path))
    except Exception as exc:
        st.error("모델을 불러오지 못했습니다.")
        st.exception(exc)
        st.stop()

    render_model_sidebar(model_path)

    st.title("Curatio")

    classifier_tab, image_search_tab, mood_search_tab = st.tabs(
        ["회화 사조 분류기", "이미지로 회화 찾기", "분위기로 회화 찾기"]
    )

    # 1. '회화 사조 분류기' 탭
    with classifier_tab:
        render_classifier_tab(model)

    # 2. '이미지로 회화 찾기' 탭
    with image_search_tab:
        render_image_search_tab(model)

    # 3. '분위기로 회화 찾기' 탭
    with mood_search_tab:
        render_mood_search_tab()
        
        
def render_model_sidebar(model_path: Path) -> None:
    with st.sidebar:
        st.header("모델")
        st.write("[Tuned] ResNet-50")
        st.caption(str(model_path.relative_to(APP_DIR)))
        st.header("분류 장르")
        for class_name in CLASSIFIER_CLASS_NAMES:
            st.write(f"{CLASS_LABELS_KO[class_name]} · `{class_name}`")
        st.header("검색 가능 장르")
        st.write("all")


# ======================================================


# 1. '회화 사조 분류기' 탭
def render_classifier_tab(model: tf.keras.Model) -> None:
    uploaded_file = st.file_uploader(
        "이미지 업로드",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=False,
    )

    if uploaded_file is None:
        st.info("분류할 회화 이미지를 업로드하세요.")
        return

    try:
        image = Image.open(uploaded_file)
    except Exception as exc:
        st.error("이미지 파일을 열 수 없습니다.")
        st.exception(exc)
        return

    image = ImageOps.exif_transpose(image).convert("RGB")

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.image(image, caption=uploaded_file.name, width="stretch")

    with right:
        with st.spinner("장르를 예측하는 중입니다..."):
            result = predict_genre(model, image)
        render_result(result)

    st.subheader("클래스별 예측 확률")
    render_probability_chart(result)


def prepare_image(image: Image.Image) -> np.ndarray:
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
    image_array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(image_array, axis=0)


def predict_genre(model: tf.keras.Model, image: Image.Image) -> pd.DataFrame:
    model_input = prepare_image(image)
    probabilities = model.predict(model_input, verbose=0)[0]
    if len(probabilities) != len(CLASSIFIER_CLASS_NAMES):
        raise ValueError(
            f"모델 출력({len(probabilities)})과 분류기 클래스 수({len(CLASSIFIER_CLASS_NAMES)})가 일치하지 않습니다."
        )

    result = pd.DataFrame(
        {
            "genre": CLASSIFIER_CLASS_NAMES,
            "label": [CLASS_LABELS_KO[name] for name in CLASSIFIER_CLASS_NAMES],
            "probability": probabilities,
        }
    )
    return result.sort_values("probability", ascending=False).reset_index(drop=True)


def render_probability_chart(result: pd.DataFrame) -> None:
    chart_data = result.copy()
    chart_data["probability_percent"] = chart_data["probability"] * 100

    chart = (
        alt.Chart(chart_data)
        .mark_bar(color="#0F52BA", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(
                "label:N",
                sort=None,
                title=None,
                axis=alt.Axis(labelAngle=0, labelColor="#f6ead3", tickColor="#c8a15a"),
            ),
            y=alt.Y(
                "probability_percent:Q",
                title="확률 (%)",
                scale=alt.Scale(domain=[0, 100]),
                axis=alt.Axis(
                    gridColor="rgba(246, 234, 211, 0.16)",
                    labelColor="#f6ead3",
                    tickColor="#c8a15a",
                    titleColor="#f6ead3",
                ),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="장르"),
                alt.Tooltip("genre:N", title="Class"),
                alt.Tooltip("probability_percent:Q", title="확률", format=".2f"),
            ],
        )
        .properties(background="transparent", height=280)
        .configure_axis(
            domainColor="rgba(200, 161, 90, 0.38)",
            labelFont="Segoe UI",
            titleFont="Segoe UI",
        )
        .configure_view(stroke=None)
    )
    st.altair_chart(chart, width="stretch", theme=None)


def render_result(result: pd.DataFrame) -> None:
    top = result.iloc[0]
    top_genre = str(top["genre"])
    top_label = str(top["label"])
    confidence = float(top["probability"])

    st.metric("예측 장르", top_label, f"{confidence * 100:.2f}%")
    st.caption(top_genre)
    st.write(CLASS_DESCRIPTIONS[top_genre])

    table = result.copy()
    table["probability"] = table["probability"].map(lambda value: f"{value * 100:.2f}%")
    table = table.rename(
        columns={
            "genre": "Class",
            "label": "장르",
            "probability": "확률",
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=248,
        row_height=34,
        column_config={
            "Class": st.column_config.TextColumn("Class", width="medium"),
            "장르": st.column_config.TextColumn("장르", width="small"),
            "확률": st.column_config.TextColumn("확률", width="small"),
        },
    )
    
    
# ======================================================


# 2. '이미지로 회화 찾기' 탭
def load_rag_config() -> dict[str, object]:
    config: dict[str, object] = {"pathlib": pathlib}
    if RAG_CONFIG_PATH.exists():
        exec(compile(RAG_CONFIG_PATH.read_text(encoding="utf-8"), str(RAG_CONFIG_PATH), "exec"), config)
    return config


def config_value(config: dict[str, object], key: str, default: object = None) -> object:
    if key in os.environ:
        return os.environ[key]

    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass

    return config.get(key, default)


def normalize_path(path_value: object) -> Path:
    path = Path(str(path_value))
    if not path.is_absolute():
        path = APP_DIR / path
    return path


def is_chroma_directory(path: Path) -> bool:
    return path.exists() and (path / "chroma.sqlite3").exists()


def find_chroma_directory(root: Path) -> Path | None:
    if is_chroma_directory(root):
        return root

    for sqlite_path in root.rglob("chroma.sqlite3"):
        return sqlite_path.parent

    return None


def download_archive_file(url: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        if output_path.stat().st_size > 0 and zipfile.is_zipfile(output_path):
            return output_path
        output_path.unlink(missing_ok=True)

    if "drive.google.com" in url:
        try:
            import gdown

            gdown.download(url=url, output=str(output_path), quiet=False, fuzzy=True)
            if output_path.exists() and output_path.stat().st_size > 0 and zipfile.is_zipfile(output_path):
                return output_path
        except Exception:
            output_path.unlink(missing_ok=True)

    request = urllib.request.Request(url, headers={"User-Agent": EXTERNAL_SEARCH_USER_AGENT})
    with urllib.request.urlopen(request, timeout=180) as response:
        with output_path.open("wb") as file:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                file.write(chunk)

    return output_path


def ensure_chroma_archive_available(archive_url: str, target_directory: Path, label: str) -> Path:
    if is_chroma_directory(target_directory):
        return target_directory

    RUNTIME_CACHE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    archive_path = RUNTIME_CACHE_DIRECTORY / "archives" / f"{label}.zip"
    extract_root = RUNTIME_CACHE_DIRECTORY / "extracted" / label

    archive_path = download_archive_file(archive_url, archive_path)
    if extract_root.exists():
        shutil.rmtree(extract_root)
    extract_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(extract_root)

    chroma_directory = find_chroma_directory(extract_root)
    if chroma_directory is None:
        raise FileNotFoundError(
            f"다운로드한 {label} archive 안에서 chroma.sqlite3를 찾지 못했습니다: {archive_path}"
        )

    target_directory.parent.mkdir(parents=True, exist_ok=True)
    if target_directory.exists():
        shutil.rmtree(target_directory)
    shutil.copytree(chroma_directory, target_directory)
    return target_directory


def url_join(base_url: str, relative_path: str) -> str:
    base_url = str(base_url or "").rstrip("/")
    relative_path = str(relative_path or "").replace("\\", "/").lstrip("/")
    if not base_url or not relative_path:
        return ""

    encoded_path = "/".join(
        urllib.parse.quote(part)
        for part in relative_path.split("/")
        if part
    )
    return f"{base_url}/{encoded_path}"


def google_drive_thumbnail_url(file_id: object, size: int = 800) -> str:
    file_id_text = str(file_id or "").strip()
    if not file_id_text:
        return ""
    return f"https://drive.google.com/thumbnail?id={urllib.parse.quote(file_id_text)}&sz=w{int(size)}"


def get_public_image_base_url() -> str:
    config = load_rag_config()
    return str(config_value(config, "PUBLIC_IMAGE_BASE_URL", "") or "").strip().rstrip("/")


def unique_paths(paths: list[Path]) -> list[Path]:
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path)
        if key not in seen:
            unique.append(path)
            seen.add(key)
    return unique


def get_chroma_directory() -> Path:
    config = load_rag_config()
    configured_path = normalize_path(config_value(config, "PERSIST_DIRECTORY", DEFAULT_CHROMA_DIRECTORY))
    candidates = unique_paths(
        [
            configured_path,
            DEFAULT_CHROMA_DIRECTORY,
            APP_DIR / "chroma_store",
            APP_DIR / "chroma_db",
        ]
    )

    for candidate in candidates:
        if is_chroma_directory(candidate):
            return candidate

    return configured_path


def get_museum_rag_model_directory() -> Path:
    config = load_rag_config()
    configured_path = normalize_path(config_value(config, "RAG_MODEL_DIRECTORY", DEFAULT_RAG_MODEL_DIRECTORY))
    candidates = unique_paths(
        [
            configured_path,
            DEFAULT_TEXT_CHROMA_DIRECTORY,
            APP_DIR / "chroma_db" / "text_index",
            Path("/kaggle/working/chroma_db/text_index"),
            Path("/content/chroma_db/text_index"),
            DEFAULT_RAG_MODEL_DIRECTORY,
            APP_DIR / "rag_model",
            Path("/kaggle/working/rag_model"),
            Path("/content/rag_model"),
        ]
    )

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return configured_path


def get_image_rag_directory() -> Path:
    config = load_rag_config()
    configured_path = normalize_path(config_value(config, "IMAGE_RAG_DIRECTORY", DEFAULT_IMAGE_CHROMA_DIRECTORY))
    archive_url = str(config_value(config, "IMAGE_RAG_ARCHIVE_URL", "") or "").strip()
    candidates = unique_paths(
        [
            configured_path,
            DEFAULT_IMAGE_CHROMA_DIRECTORY,
            RUNTIME_IMAGE_CHROMA_DIRECTORY,
            APP_DIR / "chroma_db" / "image_index",
            Path("/kaggle/working/chroma_db/image_index"),
            Path("/content/chroma_db/image_index"),
        ]
    )

    for candidate in candidates:
        if is_chroma_directory(candidate):
            return candidate

    if archive_url:
        return ensure_chroma_archive_available(
            archive_url=archive_url,
            target_directory=RUNTIME_IMAGE_CHROMA_DIRECTORY,
            label="image_index",
        )

    return configured_path


def get_dataset_roots() -> list[Path]:
    config = load_rag_config()
    roots = [
        normalize_path(config_value(config, "DATASET_PATH", APP_DIR)),
        APP_DIR,
        RUNTIME_CACHE_DIRECTORY,
        APP_DIR / "data",
        APP_DIR / "data" / "wikiart-art-movementsstyles",
        APP_DIR / "data" / "datasets" / "sivarazadi" / "wikiart-art-movementsstyles",
        APP_DIR / "dataset",
        APP_DIR / "datasets" / "sivarazadi" / "wikiart-art-movementsstyles",
        APP_DIR / "wikiart-art-movementsstyles",
        APP_DIR / "model" / "image_bank",
        APP_DIR / "model" / "top_k_images",
        APP_DIR / "image_bank",
        APP_DIR / "top_k_images",
        Path.home() / "Downloads" / "curatio",
        Path.home() / "Downloads",
    ]
    return unique_paths(roots)



@st.cache_resource(show_spinner=False)
def load_recommender(persist_directory_text: str, dataset_roots: tuple[str, ...]) -> ArtRecommenderChroma:
    return ArtRecommenderChroma(
        db_path=persist_directory_text,
        collection_name=CHROMA_COLLECTION_NAME,
        npz_path=APP_DIR / "art_vectors.npz",
        dataset_roots=dataset_roots,
    )


def get_recommender_or_stop() -> ArtRecommenderChroma:
    persist_directory = get_chroma_directory()
    dataset_roots = tuple(str(path) for path in get_dataset_roots())

    try:
        recommender = load_recommender(str(persist_directory), dataset_roots)
    except Exception as exc:
        st.warning("추천용 ChromaDB를 불러오지 못했습니다.")
        st.caption(f"저장소: {persist_directory}")
        st.exception(exc)
        st.stop()

    if recommender.count == 0:
        st.info("저장된 특징 벡터가 없습니다. rag.ipynb에서 ChromaDB 저장 셀을 실행하세요.")
        st.stop()

    return recommender


def render_recommender_status(recommender: ArtRecommenderChroma) -> None:
    left, middle, right = st.columns(3)
    left.metric("벡터 저장소", "ChromaDB")
    middle.metric("이미지 갯수", f"{recommender.count:,}개")
    dimension = recommender.embedding_dimension
    right.metric("저장된 특징 벡터", f"{dimension:,}개" if dimension else "확인 중")


def count_recommender_images(recommender: ArtRecommenderChroma) -> int:
    result = recommender.collection.get(
        limit=recommender.count,
        include=["metadatas"],
    )
    image_keys = set()
    for metadata in result.get("metadatas") or []:
        metadata = metadata or {}
        image_key = metadata.get("path") or metadata.get("relative_path") or metadata.get("filename")
        if image_key:
            image_keys.add(str(image_key))
    return len(image_keys) or recommender.count


@st.cache_resource(show_spinner=False, ttl=5 * 60)
def load_image_rag_collection(image_rag_directory_text: str):
    image_rag_directory = Path(image_rag_directory_text)
    if not image_rag_directory.exists():
        return None

    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(image_rag_directory))
        collection_names = [
            getattr(collection, "name", str(collection))
            for collection in client.list_collections()
        ]
    except Exception:
        return None

    for name in [IMAGE_RAG_COLLECTION_NAME, *collection_names]:
        try:
            collection = client.get_collection(name=name)
            if collection.count() > 0:
                return collection
        except Exception:
            continue

    return None


@st.cache_resource(show_spinner=False)
def load_clip_image_embedding_model(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def normalize_image_source(source: object) -> str:
    text = str(source or "").strip()
    if not text:
        return ""

    url_match = re.search(r"https?://[^\s,'\]\)]+", text)
    if url_match:
        return url_match.group(0)

    return text


def resolve_image_source(source: object) -> str:
    source_text = normalize_image_source(source)
    if not source_text:
        return ""

    if source_text.startswith(("http://", "https://")):
        return source_text

    source_path = Path(source_text)
    if source_path.exists():
        return str(source_path)

    for root in get_dataset_roots():
        candidate = root / source_text
        if candidate.exists():
            return str(candidate)

    public_url = url_join(get_public_image_base_url(), source_text)
    if public_url:
        return public_url

    return ""


def resolve_image_source_from_metadata(metadata: dict[str, object]) -> str:
    for key in (
        "image_url",
        "public_image_url",
        "drive_thumbnail_url",
        "thumbnail_url",
        "webContentLink",
        "webViewLink",
        "url",
        "이미지소스",
    ):
        image_uri = resolve_image_source(metadata.get(key, ""))
        if image_uri:
            return image_uri

    for key in ("drive_file_id", "file_id", "id"):
        image_uri = google_drive_thumbnail_url(metadata.get(key, ""))
        if image_uri:
            return image_uri

    relative_path = (
        metadata.get("drive_relative_path")
        or metadata.get("relative_path")
        or metadata.get("filename")
        or ""
    )
    return resolve_image_source(relative_path)


def encode_image_with_clip(image: Image.Image) -> list[float]:
    model = load_clip_image_embedding_model(IMAGE_RAG_EMBEDDING_MODEL)
    image = ImageOps.exif_transpose(image).convert("RGB")
    try:
        vector = model.encode(
            [image],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
    except ValueError as exc:
        if "Modality" in str(exc) and "image" in str(exc):
            raise ValueError(
                "현재 이미지 임베딩 모델이 이미지 입력을 지원하지 않습니다. "
                "IMAGE_RAG_EMBEDDING_MODEL을 'sentence-transformers/clip-ViT-B-32'로 설정하세요."
            ) from exc
        raise
    return np.asarray(vector, dtype=np.float32).astype(float).tolist()


def query_image_rag_recommendations(image: Image.Image, k: int = 5) -> list[dict[str, object]]:
    collection = load_image_rag_collection(str(get_image_rag_directory()))
    if collection is None:
        return []

    count = collection.count()
    if count == 0:
        return []

    query_embedding = encode_image_with_clip(image)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=max(1, min(int(k), count)),
        include=["documents", "metadatas", "distances"],
    )

    ids = (results.get("ids") or [[]])[0]
    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    recommendations: list[dict[str, object]] = []
    for index, metadata in enumerate(metadatas):
        metadata = metadata or {}
        distance = float(distances[index]) if index < len(distances) else 1.0
        similarity = max(0.0, min(100.0, (1.0 - distance) * 100.0))
        recommendations.append(
            {
                "rank": index + 1,
                "id": str(ids[index]) if index < len(ids) else str(index),
                "similarity": round(similarity, 2),
                "metadata": metadata,
                "document": documents[index] if index < len(documents) else "",
                "image_uri": resolve_image_source_from_metadata(metadata),
            }
        )

    return recommendations


def image_rag_status() -> tuple[Path, int, int | None, bool]:
    image_rag_directory = get_image_rag_directory()
    collection = load_image_rag_collection(str(image_rag_directory))
    if collection is None:
        return image_rag_directory, 0, None, False

    embedding_dimension = None
    try:
        result = collection.get(limit=1, include=["embeddings"])
        embeddings = result.get("embeddings")
        if embeddings is not None and len(embeddings) > 0:
            embedding_dimension = int(np.asarray(embeddings[0]).reshape(-1).shape[0])
    except Exception:
        embedding_dimension = None

    return image_rag_directory, collection.count(), embedding_dimension, True


def normalize_style_name(style: str) -> str:
    normalized = str(style or "").strip().replace("-", "_").replace(" ", "_")
    for class_name in CLASS_NAMES:
        if normalized.lower() == class_name.lower():
            return class_name
    return normalized


def style_label_ko(style: str) -> str:
    normalized = normalize_style_name(style)
    return CLASS_LABELS_KO.get(normalized, normalized.replace("_", " "))


def display_style_name(style: str) -> str:
    normalized = normalize_style_name(style)
    if not normalized:
        return "Unknown"
    if normalized.lower() == "japanese_art":
        return "Japanese_art"
    return normalized


def get_ollama_settings() -> tuple[str, str]:
    config = load_rag_config()
    base_url = str(config_value(config, "OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
    model_name = str(config_value(config, "OLLAMA_MODEL_NAME", "gemma4:e2b"))
    return base_url, model_name


@st.cache_resource(show_spinner=False, ttl=5 * 60)
def load_museum_rag_collection(rag_model_directory_text: str):
    rag_model_directory = Path(rag_model_directory_text)
    if not rag_model_directory.exists():
        return None

    try:
        import chromadb
        from chromadb.utils import embedding_functions

        client = chromadb.PersistentClient(path=str(rag_model_directory))
        embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=MUSEUM_RAG_EMBEDDING_MODEL
        )
        collection_names = [
            getattr(collection, "name", str(collection))
            for collection in client.list_collections()
        ]
    except Exception:
        return None

    candidates: list[str] = []
    seen: set[str] = set()
    for name in [*MUSEUM_RAG_COLLECTION_CANDIDATES, *collection_names]:
        if name and name not in seen:
            candidates.append(name)
            seen.add(name)

    for name in candidates:
        try:
            collection = client.get_collection(name=name, embedding_function=embedding_function)
            if collection.count() > 0:
                return collection
        except Exception:
            continue

    return None


def remove_file_like_tokens(value: str) -> str:
    text = re.sub(r"\S+\.(?:jpg|jpeg|png|webp|bmp)", " ", str(value or ""), flags=re.I)
    text = re.sub(r"[A-Za-z]:[\\/]\S+|/[^\s]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_museum_rag_query(filename: str, style: str, context: str = "") -> str:
    del filename
    context_text = remove_file_like_tokens(context)
    parts = [
        display_style_name(style),
        style_label_ko(style),
        context_text,
    ]
    return "\n".join(part for part in parts if str(part or "").strip())


@st.cache_data(show_spinner=False, ttl=5 * 60)
def search_museum_rag_context(query: str, rag_model_directory_text: str, n_results: int = 3) -> str:
    query = str(query or "").strip()
    if not query:
        return ""

    collection = load_museum_rag_collection(rag_model_directory_text)
    if collection is None:
        return ""

    try:
        count = collection.count()
        if count == 0:
            return ""
        results = collection.query(
            query_texts=[query],
            n_results=max(1, min(int(n_results), count)),
            include=["documents", "metadatas", "distances"],
        )
    except Exception:
        return ""

    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    formatted: list[str] = []
    seen_documents: set[str] = set()
    for index, document in enumerate(documents):
        document_text = str(document or "").strip()
        if not document_text or document_text in seen_documents:
            continue

        seen_documents.add(document_text)
        metadata = metadatas[index] if index < len(metadatas) and metadatas[index] else {}
        distance = distances[index] if index < len(distances) else None
        score_text = ""
        if isinstance(distance, (float, int)):
            score = max(0.0, min(100.0, (1.0 - float(distance)) * 100.0))
            score_text = f" / 관련도: {score:.1f}%"

        title = str(metadata.get("작품명(국문)", "")).strip()
        artist = str(metadata.get("작가명", "")).strip()
        label = " / ".join(part for part in [title, artist] if part)
        header = f"[소장품 RAG 후보 {len(formatted) + 1}{score_text}]"
        if label:
            header += f" {label}"
        formatted.append(f"{header}\n{document_text}")

    context = "\n\n".join(formatted).strip()
    if len(context) > MUSEUM_RAG_CONTEXT_MAX_CHARS:
        context = context[:MUSEUM_RAG_CONTEXT_MAX_CHARS].rstrip() + "\n..."
    return context


def clean_search_text(value: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(value or ""))
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def extract_primary_rag_identity(rag_context: str) -> tuple[str, str]:
    title_match = re.search(r"작품명\(국문\):\s*([^\n]+)", rag_context or "")
    artist_match = re.search(r"작가명:\s*([^\n]+)", rag_context or "")
    title = clean_search_text(title_match.group(1)) if title_match else ""
    artist = clean_search_text(artist_match.group(1)) if artist_match else ""
    return title, artist


def build_external_search_query(style: str, base_context: str, rag_context: str) -> str:
    title, artist = extract_primary_rag_identity(rag_context)
    if title and artist:
        return f"{title} {artist} 작품 미술관 설명"
    if title:
        return f"{title} 작품 미술관 설명"

    context_text = clean_search_text(remove_file_like_tokens(base_context))
    context_text = re.sub(r"업로드 이미지|이미지 분류 모델|예상 사조|추천 결과", " ", context_text)
    context_text = re.sub(r"\s+", " ", context_text).strip()
    style_text = f"{style_label_ko(style)} {display_style_name(style)}"
    return f"{style_text} 회화 작품 특징 {context_text}".strip()


def duckduckgo_result_url(url: str) -> str:
    if url.startswith("//"):
        url = "https:" + url
    parsed = urllib.parse.urlparse(url)
    if parsed.path.startswith("/l/"):
        target = urllib.parse.parse_qs(parsed.query).get("uddg", [""])[0]
        if target:
            return urllib.parse.unquote(target)
    return html.unescape(url)


def extract_duckduckgo_html_results(body: str, max_results: int = 3) -> list[str]:
    results: list[str] = []
    for block in re.split(r'<div class="result', body)[1:]:
        title_match = re.search(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        snippet_match = re.search(r'class="result__snippet"[^>]*>(.*?)</(?:a|div)>', block, re.S)
        if not title_match:
            continue

        title = clean_search_text(title_match.group(2))
        snippet = clean_search_text(snippet_match.group(1)) if snippet_match else ""
        url = duckduckgo_result_url(title_match.group(1))
        if not title and not snippet:
            continue

        line = f"- {title}"
        if snippet:
            line += f": {snippet}"
        if url:
            line += f" ({url})"
        results.append(line)
        if len(results) >= max_results:
            break
    return results


def flatten_duckduckgo_related_topics(items: list[object]) -> list[dict[str, str]]:
    flattened: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if "Topics" in item and isinstance(item["Topics"], list):
            flattened.extend(flatten_duckduckgo_related_topics(item["Topics"]))
            continue
        text = clean_search_text(str(item.get("Text", "")))
        url = str(item.get("FirstURL", "")).strip()
        if text:
            flattened.append({"text": text, "url": url})
    return flattened


@st.cache_data(show_spinner=False, ttl=60 * 60)
def search_external_art_context(query: str, max_results: int = 3) -> str:
    query = clean_search_text(query)
    if not query:
        return ""

    headers = {"User-Agent": EXTERNAL_SEARCH_USER_AGENT}
    api_url = "https://api.duckduckgo.com/?" + urllib.parse.urlencode(
        {
            "q": query,
            "format": "json",
            "no_redirect": "1",
            "no_html": "1",
            "skip_disambig": "1",
        }
    )
    snippets: list[str] = []

    try:
        request = urllib.request.Request(api_url, headers=headers)
        with urllib.request.urlopen(request, timeout=8) as response:
            data = json.loads(response.read().decode("utf-8"))

        abstract = clean_search_text(str(data.get("AbstractText", "")))
        source = clean_search_text(str(data.get("AbstractSource", "")))
        abstract_url = str(data.get("AbstractURL", "")).strip()
        if abstract:
            source_label = f" - {source}" if source else ""
            url_label = f" ({abstract_url})" if abstract_url else ""
            snippets.append(f"- {abstract}{source_label}{url_label}")

        for topic in flatten_duckduckgo_related_topics(data.get("RelatedTopics", [])):
            line = f"- {topic['text']}"
            if topic.get("url"):
                line += f" ({topic['url']})"
            snippets.append(line)
            if len(snippets) >= max_results:
                break
    except Exception:
        snippets = []

    if not snippets:
        html_url = "https://duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
        try:
            request = urllib.request.Request(html_url, headers=headers)
            with urllib.request.urlopen(request, timeout=8) as response:
                body = response.read().decode("utf-8", errors="ignore")
            snippets = extract_duckduckgo_html_results(body, max_results=max_results)
        except Exception:
            snippets = []

    context = "\n".join(snippets[:max_results]).strip()
    if len(context) > EXTERNAL_SEARCH_CONTEXT_MAX_CHARS:
        context = context[:EXTERNAL_SEARCH_CONTEXT_MAX_CHARS].rstrip() + "\n..."
    return context


def build_description_context(filename: str, style: str, context: str = "") -> tuple[str, bool, bool]:
    rag_model_directory = get_museum_rag_model_directory()
    rag_query = build_museum_rag_query(filename, style, context)
    rag_context = search_museum_rag_context(rag_query, str(rag_model_directory))
    external_query = build_external_search_query(style, context, rag_context)
    external_context = search_external_art_context(external_query)

    base_context = str(context or "").strip()
    context_sections: list[str] = []
    if base_context:
        context_sections.append(f"[이미지/추천 메타데이터]\n{base_context}")
    if rag_context:
        context_sections.append(f"[소장품 RAG 검색 결과]\n{rag_context}")
    if external_context:
        context_sections.append(f"[외부 검색 결과]\n검색어: {external_query}\n{external_context}")

    return "\n\n".join(context_sections), bool(rag_context), bool(external_context)


def fallback_artwork_description(filename: str, style: str, context: str = "") -> str:
    del filename
    rag_title, rag_artist = extract_primary_rag_identity(context)
    normalized_style = normalize_style_name(style)
    label = style_label_ko(normalized_style)
    style_description = CLASS_DESCRIPTIONS.get(
        normalized_style,
        "작품의 색채, 구도, 소재를 중심으로 감상하면 좋은 회화입니다.",
    )
    title_sentence = (
        f"RAG 검색 결과에서 가장 먼저 확인된 작품명은 '{rag_title}'입니다. "
        "다만 업로드 이미지와 같은 작품인지 최종 확정하려면 원본 소장처 정보 확인이 필요합니다."
        if rag_title
        else "업로드 파일명은 작품명으로 사용하지 않았으며, RAG 검색과 외부 검색만으로 실제 작품명을 확정하기 어렵습니다."
    )
    artist_sentence = (
        f"작가명은 RAG 검색 결과 기준으로 {rag_artist}로 확인됩니다."
        if rag_artist
        else "작가명은 현재 참고 정보만으로 확인하기 어렵습니다."
    )
    context_line = f"\n\n참고 정보 요약: {context}" if context else ""
    return (
        f"1. 작품명\n{title_sentence}\n\n"
        f"2. 작가와 제작 정보\n{artist_sentence} 제작 연도는 현재 참고 정보만으로 확인하기 어렵습니다.\n\n"
        f"3. 사조와 시각적 특징\n이미지 분류 결과는 {display_style_name(normalized_style)}({label}) 계열입니다. {style_description}\n\n"
        f"4. RAG 검색으로 확인한 내용\nRAG 검색 결과는 작품 후보와 설명문을 확인하기 위한 1차 근거로 사용했습니다.{context_line}\n\n"
        "5. 외부 검색으로 보강한 내용\n외부 검색 결과를 사용할 수 있는 경우에는 RAG 후보의 작품명과 작가명을 기준으로 설명을 보강했습니다. "
        "현재 fallback 응답에서는 외부 검색 내용을 문장으로 재구성하지 못했습니다.\n\n"
        "6. 종합 큐레이션\n현재 검색 근거만으로 작품을 단정하지 않고, 확인 가능한 후보와 사조적 특징을 중심으로 감상 방향을 제안합니다."
    )


@st.cache_data(show_spinner=False, ttl=60 * 60)
def generate_artwork_description(
    filename: str,
    style: str,
    context: str,
    base_url: str,
    model_name: str,
) -> str:
    prompt = f"""
        너는 미술관 큐레이터야. 업로드된 이미지의 검색 결과를 한국어로 풍성하게 설명해.
        업로드 파일명은 작품명이 아니야. 파일명을 작품명으로 쓰거나 파일명에서 작품명을 만들지 마.
        [업로드 이미지 작품 후보]에 있는 작품명, 작가명, metadata, 유사도는 CLIP 이미지 검색으로 찾아온 핵심 근거야.
        작품명은 [소장품 RAG 검색 결과]의 작품명, 작가명, 설명문을 우선 근거로 판단해.
        RAG 근거가 부족하면 [업로드 이미지 작품 후보]와 [외부 검색 결과]를 보강 근거로 사용해 가장 가능성 높은 실제 작품명을 추론해.
        그래도 특정 작품을 확정할 수 없으면 "확인 불가"라고 말하되, 어떤 후보가 왜 가까운지 설명해.
        각 항목은 단답형 표가 아니라 줄글로 서술해.

        업로드 파일명(작품명 아님): {filename}
        예상 사조: {style}
        참고 문서: {context or "없음"}

        반드시 아래 큰 제목 순서를 지켜야 돼. 각 제목 아래에는 CLIP 이미지 검색, RAG 검색 내용, 외부 검색 내용을 자연스럽게 엮어 5문장 줄글로 작성해.

        1. 작품명
        2. 작가와 제작 정보
        3. 사조와 시각적 특징
        4. CLIP 이미지 검색 및 RAG 검색으로 확인한 내용
        5. 외부 검색으로 보강한 내용
        6. 종합 큐레이션
""".strip()
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0.25,
            "num_predict": 900,
        },
    }
    request = urllib.request.Request(
        f"{base_url}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return fallback_artwork_description(filename, style, context)

    generated = str(body.get("response", "")).strip()
    return generated or fallback_artwork_description(filename, style, context)


def get_artwork_description(filename: str, style: str, context: str = "") -> tuple[str, str]:
    base_url, model_name = get_ollama_settings()
    description_context, rag_used, external_used = build_description_context(filename, style, context)
    description = generate_artwork_description(
        filename=filename,
        style=display_style_name(style),
        context=description_context,
        base_url=base_url,
        model_name=model_name,
    )
    if rag_used:
        model_name = f"{model_name} + RAG"
    if external_used:
        model_name = f"{model_name} + 외부검색"
    return model_name, description


def render_artwork_description_panel(description: str, model_name: str, key: str, height: int = 320) -> None:
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="curatio-panel-title">
                <span class="curatio-model-badge">{html.escape(model_name)}</span>
                <span>검색 결과</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.text_area(
            "검색 결과",
            value=description,
            height=height,
            key=key,
            disabled=True,
            label_visibility="collapsed",
        )


@st.cache_data(show_spinner=False)
def image_file_to_data_uri(path_text: str, mtime: float, max_width: int = 520, max_height: int = 360) -> str:
    del mtime
    path = Path(path_text)
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def recommendation_image_uri(path_text: str) -> str:
    if str(path_text).startswith(("http://", "https://")):
        return str(path_text)
    path = Path(path_text)
    try:
        mtime = path.stat().st_mtime
        return image_file_to_data_uri(str(path), mtime)
    except Exception:
        return ""


def selected_recommendation_index() -> int | None:
    selected = st.query_params.get("image_rec")
    if isinstance(selected, list):
        selected = selected[0] if selected else None
    if selected is None:
        return None
    try:
        return int(selected)
    except (TypeError, ValueError):
        return None


def artwork_title_from_metadata(metadata: dict[str, object]) -> str:
    return str(
        metadata.get("작품명(국문)")
        or metadata.get("작품명(영문)")
        or metadata.get("title")
        or metadata.get("style")
        or "작품 후보"
    ).strip()


def artwork_artist_from_metadata(metadata: dict[str, object]) -> str:
    return str(metadata.get("작가명") or metadata.get("artist") or "작가 미상").strip()


def image_candidate_context_for_docent(recommendation: dict[str, object] | None) -> str:
    if not recommendation:
        return "[업로드 이미지 작품 후보]\n이미지 인덱스에서 작품 후보를 찾지 못했습니다."

    metadata = dict(recommendation.get("metadata") or {})
    title = artwork_title_from_metadata(metadata)
    artist = artwork_artist_from_metadata(metadata)
    document = str(recommendation.get("document") or "").strip()
    image_uri = str(recommendation.get("image_uri") or "")
    chunks = [
        "[업로드 이미지 작품 후보]",
        f"유사도: {float(recommendation.get('similarity') or 0):.2f}%",
        f"작품명: {title}",
        f"작가명: {artist}",
        f"부문: {metadata.get('부문', '')}",
        f"파일명: {metadata.get('filename', '')}",
        f"상대 경로: {metadata.get('relative_path', '')}",
        f"제작년도: {metadata.get('제작년도', '')}",
        f"재료/기법: {metadata.get('재료/기법', '')}",
        f"이미지소스: {image_uri or metadata.get('이미지소스', '')}",
        f"데이터출처: {metadata.get('데이터출처', '')}",
    ]
    if document:
        chunks.append(f"문서:\n{document}")
    context = "\n".join(str(chunk) for chunk in chunks)
    if len(context) > IMAGE_RAG_CONTEXT_MAX_CHARS:
        context = context[:IMAGE_RAG_CONTEXT_MAX_CHARS].rstrip() + "\n..."
    return context


def render_image_search_tab(model: tf.keras.Model) -> None:
    del model
    st.markdown(
        '<h2 class="curatio-image-search-title">이미지로 회화 찾기</h2>',
        unsafe_allow_html=True,
    )
    image_rag_directory, image_count, embedding_dimension, image_ready = image_rag_status()
    left_status, middle_status, right_status = st.columns(3)
    left_status.metric("벡터 저장소", "ChromaDB")
    middle_status.metric("이미지 갯수", "42,500개")
    right_status.metric(
        "저장된 특징 벡터", "128차원")

    if not image_ready:
        st.warning("이미지 인덱스를 아직 불러오지 못했습니다. 먼저 `similarity_recommender.ipynb`를 실행해 주세요.")
        st.caption(f"확인한 경로: {image_rag_directory}")

    uploaded_file = st.file_uploader(
        "이미지 업로드",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=False,
        key="recommendation_image_uploader",
    )

    if uploaded_file is None:
        st.markdown(
            '<div class="curatio-image-search-note">검색할 이미지를 업로드하세요.</div>',
            unsafe_allow_html=True,
        )
        return

    try:
        image = Image.open(uploaded_file)
    except Exception as exc:
        st.error("이미지 파일을 열 수 없습니다.")
        st.exception(exc)
        return

    image = ImageOps.exif_transpose(image).convert("RGB")
    top_k = st.number_input(
        "추천 개수",
        min_value=3,
        max_value=20,
        value=int(st.session_state.get("image_top_k", 10)),
        step=1,
        key="image_top_k",
    )

    if not image_ready:
        st.stop()

    with st.spinner("CLIP 이미지 인덱스에서 업로드 이미지와 가까운 작품을 찾는 중입니다..."):
        recommendations = query_image_rag_recommendations(image, k=int(top_k))

    best_match = recommendations[0] if recommendations else None
    best_metadata = dict(best_match.get("metadata") or {}) if best_match else {}
    candidate_context = image_candidate_context_for_docent(best_match)
    candidate_style = str(best_metadata.get("부문") or CLASSIFIER_CLASS_NAMES[0])

    with st.spinner("업로드 이미지의 작품 정보를 찾고 Gemma가 해설하는 중입니다..."):
        model_name, description = get_artwork_description(
            filename=uploaded_file.name,
            style=candidate_style,
            context=candidate_context,
        )

    st.markdown('<div class="curatio-search-layout">', unsafe_allow_html=True)
    left, right = st.columns([0.95, 1.1], gap="large")
    with left:
        st.image(image, caption=uploaded_file.name, width="stretch")
    with right:
        render_artwork_description_panel(
            description=description,
            model_name=model_name,
            key="uploaded_image_description",
            height=330,
        )
    st.markdown("</div>", unsafe_allow_html=True)

    section_left, section_right = st.columns([1, 0.22], vertical_alignment="bottom")
    with section_left:
        st.markdown(
            '<div id="similar-image-recommendations" class="curatio-section-head"><h3>비슷한 이미지 추천</h3></div>',
            unsafe_allow_html=True,
        )

    render_image_recommendation_gallery(recommendations)


def render_image_recommendation_gallery(recommendations: list[dict[str, object]]) -> None:
    if not recommendations:
        st.info("추천 결과가 없습니다.")
        return

    columns = st.columns(4, gap="large")
    for index, row in enumerate(recommendations):
        with columns[index % 4]:
            metadata = dict(row.get("metadata") or {})
            title = artwork_title_from_metadata(metadata)
            artist = artwork_artist_from_metadata(metadata)
            category = str(metadata.get("부문") or "")
            filename = str(metadata.get("filename") or "")
            similarity = float(row.get("similarity") or 0)
            image_uri = recommendation_image_uri(str(row.get("image_uri") or ""))
            if image_uri:
                image_markup = f'<img src="{html.escape(image_uri)}" alt="{html.escape(title)}">'
            else:
                image_markup = '<div style="height:120px; display:grid; place-items:center; border:1px solid rgba(200,161,90,.46);">이미지 없음</div>'

            st.markdown(
                f"""
                <div class="curatio-rec-card">
                    {image_markup}
                    <div class="curatio-rec-style">
                        {html.escape(title)}
                        <span>{html.escape(artist)} · {html.escape(category)} · {html.escape(filename)} · {similarity:.1f}%</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


@st.dialog(" ", width="large", dismissible=True, on_dismiss="ignore")
def render_recommendation_dialog(row: dict[str, object]) -> None:
    style = str(row.get("style", ""))
    filename = str(row.get("filename", ""))
    document = str(row.get("document", ""))
    model_name, description = get_artwork_description(
        filename=filename,
        style=style,
        context=document,
    )

    left, right = st.columns([1.05, 1.2], gap="large")
    with left:
        st.image(str(row.get("resolved_path", "")), width="stretch")
    with right:
        render_artwork_description_panel(
            description=description,
            model_name=model_name,
            key=f"recommendation_description_{row.get('id', filename)}",
            height=360,
        )


# ======================================================


# 3. '분위기로 회화 찾기' 탭
def render_mood_search_tab() -> None:
    st.markdown(
        '<h2 class="curatio-mood-search-title">분위기로 비슷한 회화 추천</h2>',
        unsafe_allow_html=True,
    )
    recommender = get_recommender_or_stop()
    render_mood_recommender_status(recommender)

    keyword_column, _ = st.columns([0.34, 0.66])
    with keyword_column:
        keyword = st.selectbox(
            "분위기 키워드",
            recommender.mood_keywords(),
            index=0,
            key="mood_keyword",
        )

    section_left, section_right = st.columns([1, 0.22], vertical_alignment="bottom")
    with section_left:
        st.markdown(
            '<div id="mood-image-recommendations" class="curatio-section-head"><h3>비슷한 이미지 추천</h3></div>',
            unsafe_allow_html=True,
        )
    with section_right:
        top_k = st.number_input(
            "추천 개수",
            min_value=3,
            max_value=20,
            value=8,
            step=1,
            key="mood_top_k",
        )

    with st.spinner("분위기와 가까운 회화를 찾는 중입니다..."):
        try:
            recommendations = recommender.recommend_by_keyword(keyword, k=int(top_k))
        except Exception as exc:
            st.error("분위기 추천을 계산하지 못했습니다.")
            st.exception(exc)
            return

    render_mood_recommendation_gallery(recommendations)


def render_mood_recommender_status(recommender: ArtRecommenderChroma) -> None:
    left, middle, right = st.columns(3)
    left.metric("벡터 저장소", "ChromaDB")
    middle.metric("이미지 갯수", f"{recommender.count:,}개")
    dimension = recommender.embedding_dimension
    right.metric("저장된 특징 벡터", f"{dimension:,}차원" if dimension else "확인 중")


def selected_mood_recommendation_index() -> int | None:
    selected = st.query_params.get("mood_rec")
    if isinstance(selected, list):
        selected = selected[0] if selected else None
    if selected is None:
        return None
    try:
        return int(selected)
    except (TypeError, ValueError):
        return None


def render_mood_recommendation_gallery(recommendations: list[Recommendation]) -> None:
    if not recommendations:
        st.info("추천 결과가 없습니다.")
        return

    rows = [recommendation.to_dict() for recommendation in recommendations]
    columns = st.columns(4, gap="large")
    for index, row in enumerate(rows):
        with columns[index % 4]:
            style = display_style_name(row["style"])
            style_ko = style_label_ko(row["style"])
            image_uri = recommendation_image_uri(str(row["resolved_path"])) if row["exists"] else ""
            if image_uri:
                image_markup = f'<img src="{html.escape(image_uri)}" alt="{html.escape(str(row["filename"]))}">'
            else:
                image_markup = '<div style="height:120px; display:grid; place-items:center; border:1px solid rgba(200,161,90,.46);">이미지 없음</div>'

            st.markdown(
                f"""
                <a class="curatio-rec-card" href="?mood_rec={index}#mood-image-recommendations">
                    {image_markup}
                    <div class="curatio-rec-style">
                        {html.escape(style)}
                        <span>({html.escape(style_ko)})</span>
                    </div>
                </a>
                """,
                unsafe_allow_html=True,
            )

    selected_index = selected_mood_recommendation_index()
    if selected_index is not None and 0 <= selected_index < len(rows):
        render_recommendation_dialog(rows[selected_index])


if __name__ == "__main__":
    main()
