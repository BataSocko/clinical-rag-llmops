from openai import OpenAI
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from src.config import settings

ABSTENTION_MESSAGE = (
    "Not in the clinical protocols: no matching guideline met the confidence threshold."
)


class ClinicalRAG:
    def __init__(self) -> None:
        self.encoder = SentenceTransformer(settings.EMBEDDING_MODEL)
        self.client = QdrantClient(path=str(settings.QDRANT_PATH))
        self.llm_client = (
            OpenAI(api_key=settings.OPENAI_API_KEY) if settings.OPENAI_API_KEY else None
        )

    def close(self) -> None:
        self.client.close()

    def retrieve(self, query: str, top_k: int = settings.TOP_K) -> list[dict]:
        query_vector = self.encoder.encode(query).tolist()
        search_result = self.client.query_points(
            collection_name=settings.COLLECTION_NAME,
            query=query_vector,
            limit=top_k,
        )
        results = []
        for hit in search_result.points:
            results.append(
                {
                    "text": hit.payload["text"],
                    "source": hit.payload["source"],
                    "score": round(float(hit.score), 4),
                }
            )
        return results

    def generate_answer(
        self,
        query: str,
        contexts: list[dict],
        confidence_threshold: float = 0.80,
    ) -> tuple[str, bool]:
        if not contexts or contexts[0]["score"] < confidence_threshold:
            return ABSTENTION_MESSAGE, True

        context_block = "\n\n".join([f"[{c['source']}] {c['text']}" for c in contexts])

        if not self.llm_client and settings.OPENAI_API_KEY:
            self.llm_client = OpenAI(api_key=settings.OPENAI_API_KEY)

        if self.llm_client:
            prompt = (
                "You are a clinical decision support assistant. Answer the question using ONLY the provided context. "
                "If the answer is not in the context, say you do not have enough information. Cite the source file.\n\n"
                f"Context:\n{context_block}\n\nQuestion: {query}"
            )
            response = self.llm_client.chat.completions.create(
                model=settings.LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            answer = response.choices[0].message.content or ABSTENTION_MESSAGE
            abstained = "not have enough information" in answer.lower()
            return answer, abstained

        top_context = contexts[0]
        answer = (
            f"Based on {top_context['source']} (relevance score: {top_context['score']}):\n\n"
            f"{top_context['text']}"
        )
        return answer, False

    def ask(self, query: str, confidence_threshold: float = 0.80) -> dict:
        contexts = self.retrieve(query)
        answer, abstained = self.generate_answer(
            query, contexts, confidence_threshold=confidence_threshold
        )
        return {
            "question": query,
            "answer": answer,
            "abstained": abstained,
            "sources": contexts,
        }
