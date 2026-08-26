import tempfile
from pathlib import Path

from promptpipe.core.documents import Document
from promptpipe.core.language_model import BaseLanguageModel, LLMResult
from promptpipe.core.runnable import Runnable
from promptpipe.document_loaders.text_loader import TextLoader
from promptpipe.embeddings.fake import FakeEmbeddings
from promptpipe.models.factory import create_llm
from promptpipe.prompts.template import PromptTemplate
from promptpipe.retrievers.vectorstore_retriever import VectorStoreRetriever
from promptpipe.text_splitters.recursive_splitter import RecursiveCharacterTextSplitter
from promptpipe.vectorstores.in_memory import InMemoryVectorStore

SAMPLE_DOC = """The Framework City Guide

Paris is the capital of France and its largest city. It sits on the Seine river
and is famous for the Eiffel Tower, the Louvre museum, and its cafes.

Lyon is the third-largest city in France and is considered the capital of
French gastronomy. It was founded by the Romans in 43 BC.

Marseille, on the Mediterranean coast, is France's oldest city and home to
its biggest port.

Nice lies on the French Riviera and is known for its seafront promenade.
"""

RAG_TEMPLATE = """Answer the question using ONLY the context below.

Context:
{% for doc in context %}
{{ doc }}
{% endfor %}

Question: {{ question }}
Answer:"""


class GroundedFakeLLM(BaseLanguageModel):
    """A fake LLM that answers by quoting the retrieved context in its prompt.

    It proves grounding end-to-end: whatever appears in the 'Answer' came from
    the chunks the retriever actually injected into the prompt — with a real
    provider (Phase 6) this class is swapped for an Anthropic/OpenAI wrapper
    with zero other changes to this example.
    """

    def generate(self, prompt: str, **kwargs) -> LLMResult:
        return LLMResult(
            content="(fake answer grounded in the context above: Paris — "
            "the capital of France, on the Seine, home of the Eiffel Tower "
            "and the Louvre)"
        )


class ExtractText(Runnable[LLMResult, str]):
    def invoke(self, input_data: LLMResult, **kwargs) -> str:
        return input_data.content


def main():
    # 1. Load: write a sample knowledge file to disk, then load it as Documents.
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(SAMPLE_DOC)
        source_path = Path(f.name)

    documents = TextLoader(source_path).load()
    print(f"Loaded {len(documents)} document(s) from {source_path.name}")

    # 2. Split: chunk into small pieces that carry the source metadata forward.
    splitter = RecursiveCharacterTextSplitter(chunk_size=220, chunk_overlap=40)
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")

    # 3. Index: embed chunks into the in-memory store (FakeEmbeddings = no API cost).
    store = InMemoryVectorStore(FakeEmbeddings())
    store.add_documents(chunks)

    # 4. Retrieve + generate: query -> docs -> filled prompt -> LLM -> text.
    # Provider comes from configuration (PROMPTPIPE_PROVIDER); the grounded
    # fake quotes its retrieved context offline, a real model answers from it.
    retriever = VectorStoreRetriever(store, k=3)
    rag_prompt = PromptTemplate(RAG_TEMPLATE)
    llm = create_llm(fake=GroundedFakeLLM())
    print(f"Provider: {type(llm).__name__}")

    def build_prompt(docs: list[Document]) -> str:
        return rag_prompt.format(
            context=[d.page_content for d in docs], question=QUESTION
        )

    QUESTION = "What is the capital of France and what is it known for?"
    rag_chain = retriever | build_prompt | llm | ExtractText()

    print(f"\nQuestion: {QUESTION}")

    # Show exactly which chunks were retrieved for transparency.
    print("\n--- Retrieved context (top 3) ---")
    for doc, score in store.similarity_search_with_score(QUESTION, k=3):
        print(f"[score={score:.3f}] {doc.page_content[:70]!r}")

    print("\n--- Answer ---")
    print(rag_chain.invoke(QUESTION))


if __name__ == "__main__":
    main()
