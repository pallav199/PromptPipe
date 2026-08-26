"""Phase 7 demo: token streaming and native async on the same Runnable contract."""

import asyncio

from promptpipe.models.factory import create_llm
from promptpipe.models.fake import FakeLLM


def stream_demo(llm):
    print("--- Streaming (one token-ish chunk at a time) ---")
    for chunk in llm.stream("Tell me something short."):
        print(chunk, end="", flush=True)
    print("\n")


async def async_demo(llm):
    print("--- Async (three concurrent ainvoke calls) ---")
    results = await asyncio.gather(*(llm.ainvoke(f"Question {i}") for i in range(1, 4)))
    for i, result in enumerate(results, start=1):
        print(f"Answer {i}: {result.content} | usage={result.usage['total_tokens']}t")


def main():
    # Same configuration story as every example: PROMPTPIPE_PROVIDER picks the
    # backend; providers implement stream()/ainvoke() with their native SDKs,
    # while the fake streams word-by-word so this demo works offline.
    llm = create_llm(fake=FakeLLM(response="Streaming and async are composable."))
    print(f"Provider: {type(llm).__name__}\n")

    stream_demo(llm)
    asyncio.run(async_demo(llm))


if __name__ == "__main__":
    main()
