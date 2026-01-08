from abc import ABC, abstractmethod
import os

from openai import OpenAI


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        pass


class OpenAILLM(LLMProvider):
    def __init__(self, api_key: str | None = None, model: str | None = None, temperature: float = 0.0):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key must be provided or set in OPENAI_API_KEY environment variable")

        self.model = model or os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
        self.temperature = temperature
        self.client = OpenAI(api_key=self.api_key)

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 1000) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content

    def get_model_name(self) -> str:
        return self.model


def get_llm_provider(provider_name: str = "openai", **kwargs) -> LLMProvider:
    if provider_name.lower() == "openai":
        return OpenAILLM(**kwargs)
    else:
        raise ValueError(f"Unknown LLM provider: {provider_name}")
