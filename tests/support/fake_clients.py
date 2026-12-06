"""Stand-in chat clients for the hosted model tests."""

from types import SimpleNamespace


def anthropic_message(text: str):
    from anthropic.types import Message, TextBlock, Usage

    return Message(
        id="msg_test",
        type="message",
        content=[TextBlock(type="text", text=text)],
        model="claude-haiku-4-5-20251001",
        role="assistant",
        stop_reason="end_turn",
        usage=Usage(input_tokens=3, output_tokens=2),
    )


class FakeAnthropicMessages:
    def __init__(self, created: dict) -> None:
        self._created = created

    def create(self, **kwargs):
        self._created["request"] = kwargs
        return anthropic_message(" Cited answer. ")

    def stream(self, **kwargs):
        self._created["request"] = kwargs
        return FakeAnthropicStream()


class FakeAnthropicStream:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    @property
    def text_stream(self):
        yield ""
        yield "Cited "
        yield "answer."


class FakeAnthropic:
    def __init__(self, **kwargs) -> None:
        self.init_kwargs = kwargs
        self.messages = FakeAnthropicMessages(kwargs)


class FakeOpenAI:
    """Captures the OpenAI client constructor and the chat completion request."""

    def __init__(self, **kwargs) -> None:
        self.init_kwargs = kwargs
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if kwargs.get("stream"):
            return FakeOpenAIStream(
                [
                    SimpleNamespace(choices=[]),
                    SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=""))]),
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="Hosted "))]
                    ),
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="answer."))]
                    ),
                ]
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=" Hosted answer. "))]
        )


class FakeOpenAIStream:
    """List of deltas with the close the OpenAI stream object provides."""

    def __init__(self, chunks: list) -> None:
        self._chunks = chunks
        self.closed = False

    def __iter__(self):
        return iter(self._chunks)

    def close(self) -> None:
        self.closed = True
