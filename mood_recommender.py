from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import chromadb
import numpy as np
from PIL import Image, ImageOps


IMAGE_SIZE = (224, 224)
DEFAULT_COLLECTION_NAME = "feature_vectors"
DEFAULT_MOOD_STYLES: dict[str, tuple[str, ...]] = {
    "화려하고 극적인 분위기": ("Baroque",),
    "여백의 미와 차분함": ("Japanese_Art",),
    "자연스럽고 일상적인 느낌": ("Realism",),
    "신비롭고 장식적인 패턴": ("Art_Nouveau",),
    "성스럽고 경건한 느낌": ("Baroque", "Neoclassicism", "Academic_Art"),
    "고전적이고 균형 잡힌 분위기": ("Neoclassicism", "Academic_Art"),
    "강렬하고 감정적인 표현": ("Expressionism",),
    "원초적이고 투박한 에너지": ("Primitivism",),
}


@dataclass(frozen=True)
class Recommendation:
    rank: int
    id: str
    path: str
    resolved_path: str
    exists: bool
    style: str
    filename: str
    relative_path: str
    document: str
    similarity_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ArtRecommenderChroma:
    """ChromaDB 기반 회화 추천 연산을 담당한다."""

    def __init__(
        self,
        db_path: str | Path = "./chroma_store",
        collection_name: str = DEFAULT_COLLECTION_NAME,
        npz_path: str | Path | None = None,
        dataset_roots: Iterable[str | Path] | None = None,
        mood_styles: dict[str, Sequence[str]] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.collection_name = collection_name
        self.dataset_roots = tuple(Path(root) for root in (dataset_roots or ()))
        self.mood_styles = {
            keyword: tuple(styles)
            for keyword, styles in (mood_styles or DEFAULT_MOOD_STYLES).items()
        }
        self._centroid_cache: dict[tuple[str, ...], np.ndarray] = {}

        npz = Path(npz_path) if npz_path else None
        if not self.db_path.exists() and (npz is None or not npz.exists()):
            raise FileNotFoundError(f"ChromaDB 저장소가 없습니다: {self.db_path}")

        self.client = chromadb.PersistentClient(path=str(self.db_path))
        self.collection = self._load_collection(npz)
        self.collection_name = self.collection.name
        self.count = self.collection.count()
        self.embedding_dimension = self._detect_embedding_dimension()

    def _load_collection(self, npz_path: Path | None):
        collections = {collection.name: collection for collection in self.client.list_collections()}

        collection = collections.get(self.collection_name)
        if collection is not None:
            collection = self.client.get_collection(self.collection_name)
            if collection.count() == 0 and npz_path is not None and npz_path.exists():
                self._add_npz_vectors(collection, npz_path)
            return collection

        if npz_path is not None and npz_path.exists():
            collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self._add_npz_vectors(collection, npz_path)
            return collection

        raise ValueError(f"사용 가능한 ChromaDB 컬렉션이 없습니다: {self.collection_name}")

    @staticmethod
    def _add_npz_vectors(collection, npz_path: Path) -> None:
        data = np.load(npz_path, allow_pickle=True)
        vectors = data["vectors"].astype(np.float32)
        paths = data["paths"]
        ids = [str(index) for index in range(len(paths))]
        metadatas = [{"path": str(path), "filename": Path(str(path)).name} for path in paths]

        collection.add(
            ids=ids,
            embeddings=vectors.tolist(),
            metadatas=metadatas,
        )

    def _detect_embedding_dimension(self) -> int | None:
        if self.collection.count() == 0:
            return None

        result = self.collection.get(limit=1, include=["embeddings"])
        embeddings = result.get("embeddings")
        if embeddings is None or len(embeddings) == 0:
            return None

        return int(np.asarray(embeddings[0]).reshape(-1).shape[0])

    @staticmethod
    def prepare_image(image: Image.Image) -> np.ndarray:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = image.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
        image_array = np.asarray(image, dtype=np.float32)
        return np.expand_dims(image_array, axis=0)

    @staticmethod
    def build_feature_extractor(
        model: Any,
        output_dimension: int | None = None,
        fallback_layer_index: int = -2,
    ) -> Any:
        import tensorflow as tf

        if output_dimension is not None:
            for layer in reversed(model.layers):
                output_shape = getattr(layer.output, "shape", None)
                if output_shape is None or len(output_shape) != 2:
                    continue
                if output_shape[-1] is not None and int(output_shape[-1]) == output_dimension:
                    return tf.keras.Model(inputs=model.inputs, outputs=layer.output)

        return tf.keras.Model(inputs=model.inputs, outputs=model.layers[fallback_layer_index].output)

    def extract_feature_vector(self, image: Image.Image, feature_extractor: Any) -> np.ndarray:
        model_input = self.prepare_image(image)
        vector = feature_extractor.predict(model_input, verbose=0)[0]
        return np.asarray(vector, dtype=np.float32).reshape(-1)

    def recommend_by_image(
        self,
        image: Image.Image,
        feature_extractor: Any,
        k: int = 5,
    ) -> list[Recommendation]:
        query_vector = self.extract_feature_vector(image, feature_extractor)
        return self.get_top_k_recommendations(query_vector, k=k)

    def recommend_by_keyword(self, keyword: str, k: int = 5) -> list[Recommendation]:
        if keyword not in self.mood_styles:
            raise ValueError(f"알 수 없는 분위기 키워드입니다: {keyword}")

        query_vector = self._centroid_for_styles(self.mood_styles[keyword])
        return self.get_top_k_recommendations(query_vector, k=k)

    def get_top_k_recommendations(self, target_vector: np.ndarray, k: int = 5) -> list[Recommendation]:
        if self.collection.count() == 0:
            return []

        query_embedding = np.asarray(target_vector, dtype=np.float32).reshape(-1)
        if self.embedding_dimension is not None and query_embedding.shape[0] != self.embedding_dimension:
            raise ValueError(
                "검색 벡터 차원이 ChromaDB 임베딩 차원과 다릅니다: "
                f"{query_embedding.shape[0]} != {self.embedding_dimension}"
            )

        n_results = max(1, min(int(k), self.collection.count()))
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            include=["metadatas", "documents", "distances"],
        )
        return self._format_query_results(results)

    def _format_query_results(self, results: dict[str, Any]) -> list[Recommendation]:
        ids = (results.get("ids") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        documents = (results.get("documents") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        recommendations: list[Recommendation] = []
        for index, item_id in enumerate(ids):
            metadata = metadatas[index] if index < len(metadatas) and metadatas[index] else {}
            document = documents[index] if index < len(documents) and documents[index] else ""
            distance = float(distances[index]) if index < len(distances) else 1.0
            raw_path = str(metadata.get("path", ""))
            resolved_path = self._resolve_image_path(metadata)
            image_url = str(metadata.get("image_url") or metadata.get("drive_url") or metadata.get("url") or "")
            display_path = str(resolved_path) if resolved_path.exists() else image_url
            similarity_score = max(0.0, min(100.0, (1.0 - distance) * 100.0))

            recommendations.append(
                Recommendation(
                    rank=index + 1,
                    id=str(item_id),
                    path=raw_path,
                    resolved_path=display_path,
                    exists=resolved_path.exists() or bool(image_url),
                    style=str(metadata.get("style", "unknown")),
                    filename=str(metadata.get("filename", resolved_path.name)),
                    relative_path=str(metadata.get("relative_path", "")),
                    document=(
                        f"{document}\n"
                        f"metadata={metadata}\n"
                        f"image_url={image_url}"
                    ).strip(),
                    similarity_score=round(similarity_score, 2),
                )
            )

        return recommendations

    def _resolve_image_path(self, metadata: dict[str, Any]) -> Path:
        raw_path = str(metadata.get("path", ""))
        if raw_path:
            image_path = Path(raw_path)
            if image_path.exists():
                return image_path
        else:
            image_path = Path("")

        relative_path = str(metadata.get("relative_path", ""))
        if relative_path:
            for root in self.dataset_roots:
                candidate = root / relative_path
                if candidate.exists():
                    return candidate

        drive_relative_path = str(metadata.get("drive_relative_path", ""))
        if drive_relative_path:
            for root in self.dataset_roots:
                candidate = root / drive_relative_path
                if candidate.exists():
                    return candidate

        filename = str(metadata.get("filename", ""))
        if filename:
            for root in self.dataset_roots:
                direct_candidate = root / filename
                if direct_candidate.exists():
                    return direct_candidate

                try:
                    matches = list(root.rglob(filename)) if root.exists() else []
                except OSError:
                    matches = []
                if matches:
                    return matches[0]

        return image_path

    def _centroid_for_styles(self, styles: Sequence[str]) -> np.ndarray:
        key = tuple(sorted(set(styles)))
        if key in self._centroid_cache:
            return self._centroid_cache[key]

        vectors = []
        for vector, metadata in self._iter_collection_vectors():
            if str(metadata.get("style", "")) in key:
                vectors.append(vector)

        if not vectors:
            raise ValueError(f"선택한 분위기에 해당하는 벡터가 없습니다: {', '.join(key)}")

        centroid = np.mean(np.vstack(vectors), axis=0).astype(np.float32)
        self._centroid_cache[key] = centroid
        return centroid

    def _iter_collection_vectors(self, batch_size: int = 5000):
        total = self.collection.count()
        for offset in range(0, total, batch_size):
            result = self.collection.get(
                limit=min(batch_size, total - offset),
                offset=offset,
                include=["metadatas", "embeddings"],
            )
            embeddings = result.get("embeddings")
            metadatas = result.get("metadatas") or []
            if embeddings is None:
                continue

            for embedding, metadata in zip(embeddings, metadatas):
                yield np.asarray(embedding, dtype=np.float32).reshape(-1), metadata or {}

    def available_styles(self) -> list[str]:
        styles = set()
        total = self.collection.count()
        for offset in range(0, total, 5000):
            result = self.collection.get(
                limit=min(5000, total - offset),
                offset=offset,
                include=["metadatas"],
            )
            for metadata in result.get("metadatas") or []:
                style = (metadata or {}).get("style")
                if style:
                    styles.add(str(style))
        return sorted(styles)

    def mood_keywords(self) -> list[str]:
        return list(self.mood_styles.keys())

    def styles_for_keyword(self, keyword: str) -> tuple[str, ...]:
        return self.mood_styles.get(keyword, ())
