from promptpipe.models.factory import create_llm
from promptpipe.models.fake import FakeLLM
from promptpipe.parsers.json_parser import JSONOutputParser
from promptpipe.prompts.template import PromptTemplate


def main():
    # 1. Initialize components.
    # The provider comes from configuration (PROMPTPIPE_PROVIDER in .env /
    # environment): "fake" by default, or anthropic/openai with an API key —
    # no code changes needed either way.
    template = PromptTemplate(
        'Tell me a joke about {{ topic }}. Output it in JSON format like {"joke": "..."}'
    )
    llm = create_llm(
        fake=FakeLLM(
            response='{"joke": "Why did the chicken cross the road? To get to the other side!"}'
        )
    )
    parser = JSONOutputParser()
    print(f"Provider: {type(llm).__name__}")

    # 2. Chain them together using the pipe operator
    chain = template | llm | parser

    # 3. Invoke the chain
    result = chain.invoke({"topic": "chickens"})

    print("Result:")
    print(result)


if __name__ == "__main__":
    main()
