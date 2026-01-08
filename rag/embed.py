from abc import ABC, abstractmethod
from typing import List
import os

import numpy as np
from openai import OpenAI


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed_text(self, text: str) -> np.ndarray:
        pass

    @abstractmethod
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        pass

    @abstractmethod
    def get_dimension(self) -> int:
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        pass


class OpenAIEmbedding(EmbeddingProvider):
    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key must be provided or set in OPENAI_API_KEY environment variable")

        self.model = model or os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        self.client = OpenAI(api_key=self.api_key)
        self._dimensions = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }

    def embed_text(self, text: str) -> np.ndarray:
        response = self.client.embeddings.create(model=self.model, input=text)
        return np.array(response.data[0].embedding, dtype=np.float32)

    def embed_batch(self, texts: List[str], batch_size: int = 100) -> np.ndarray:
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self.client.embeddings.create(model=self.model, input=batch)
            batch_embeddings = [np.array(item.embedding, dtype=np.float32) for item in response.data]
            all_embeddings.extend(batch_embeddings)
        return np.array(all_embeddings)

    def get_dimension(self) -> int:
        return self._dimensions.get(self.model, 1536)

    def get_model_name(self) -> str:
        return self.model


def get_embedding_provider(provider_name: str = "openai", **kwargs) -> EmbeddingProvider:
    if provider_name.lower() == "openai":
        return OpenAIEmbedding(**kwargs)
    else:
        raise ValueError(f"Unknown embedding provider: {provider_name}")
