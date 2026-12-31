import logging
import re
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from src.config import settings

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 0) -> list[str]:
    """Deli tekst po logičkim protokolima ili pasusima bez sečenja rečenica."""
    # Prvo pokušaj deljenje po naslovima protokola (npr. PROTOCOL 1:, PROTOCOL 2:)
    sections = re.split(
        r"\n(?=(?:PROTOCOL|SECTION|GUIDELINE)\s*\d*[:\-])",
        text.strip(),
        flags=re.IGNORECASE,
    )
    chunks = []

    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        if len(sec) <= max(chunk_size, 800):
            chunks.append(sec)
        else:
            # Ako je jedna sekcija baš dugačka, podeli po pasusima (\n\n)
            for para in sec.split("\n\n"):
                para = para.strip()
                if para:
                    chunks.append(para)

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
