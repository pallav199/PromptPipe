from promptpipe.models.fake import FakeLLM
from promptpipe.prompts.template import PromptTemplate
from promptpipe.parsers.json_parser import JSONOutputParser

def main():
    # 1. Initialize components
    template = PromptTemplate("Tell me a joke about {{ topic }}. Output it in JSON format like {\"joke\": \"...\"}")
    llm = FakeLLM(response='{"joke": "Why did the chicken cross the road? To get to the other side!"}')
    parser = JSONOutputParser()
    
    # 2. Chain them together using the pipe operator
    chain = template | llm | parser
    
    # 3. Invoke the chain
    result = chain.invoke({"topic": "chickens"})
    
    print("Result:")
    print(result)

if __name__ == "__main__":
    main()
