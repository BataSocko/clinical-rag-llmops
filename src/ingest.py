import logging
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from src.config import settings

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def chunk_text(text: str, chunk_size: int, overlap: int = 0) -> list[str]:
    """Deli tekst po logičkim pasusima i poštuje granice rečenica."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []

    for para in paragraphs:
        if len(para) <= chunk_size:
            chunks.append(para)
        else:
            # Ako je pasus duži od chunk_size, deli ga po rečenicama
            sentences = [s.strip() + "." for s in para.split(".") if s.strip()]
            current_chunk = ""
            for sentence in sentences:
                if len(current_chunk) + len(sentence) + 1 <= chunk_size:
                    current_chunk = f"{current_chunk} {sentence}".strip()
                else:
                    if current_chunk:
                        chunks.append(current_chunk)
                    current_chunk = sentence
            if current_chunk:
                chunks.append(current_chunk)

    return chunks


def run_ingestion(client: QdrantClient | None = None) -> int:
    logger.info("Loading embedding model: %s", settings.EMBEDDING_MODEL)
    encoder = SentenceTransformer(settings.EMBEDDING_MODEL)
    vector_size = encoder.get_sentence_embedding_dimension()

    settings.QDRANT_PATH.mkdir(parents=True, exist_ok=True)
    owns_client = client is None
    if owns_client:
        client = QdrantClient(path=str(settings.QDRANT_PATH))

    try:
        if client.collection_exists(settings.COLLECTION_NAME):
            client.delete_collection(settings.COLLECTION_NAME)

        client.create_collection(
            collection_name=settings.COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

        points = []
        point_id = 0

        for file_path in sorted(Path(settings.DATA_DIR).glob("*.txt")):
            raw_text = file_path.read_text(encoding="utf-8")
            chunks = chunk_text(raw_text, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
            embeddings = encoder.encode(chunks).tolist()

            for chunk, vector in zip(chunks, embeddings):
                points.append(
                    PointStruct(
                        id=point_id,
                        vector=vector,
                        payload={"text": chunk, "source": file_path.name},
                    )
                )
                point_id += 1

        if points:
            client.upsert(collection_name=settings.COLLECTION_NAME, points=points)

        logger.info("Successfully indexed %d chunks into Qdrant.", len(points))
        return len(points)
    finally:
        if owns_client:
            client.close()


if __name__ == "__main__":
    run_ingestion()
