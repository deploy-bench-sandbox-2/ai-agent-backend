import re
from collections.abc import Iterator
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

CLOSING = (
    "This reply comes from a deterministic stub model that always produces the same words "
    "for the same input. It has no network access and needs no external key. "
    "Each word is emitted as its own token so that a client can watch the stream grow slowly. "
    "The retrieved documents above were ranked by cosine distance over hash based embeddings."
)


def build_answer(messages: list[BaseMessage]) -> str:
    return f"{messages[-1].text.strip()} {CLOSING}"


class StubChatModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "deterministic-stub"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        message = AIMessage(content=build_answer(messages))
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        for piece in re.findall(r"\S+\s*", build_answer(messages)):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
            if run_manager:
                run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk
