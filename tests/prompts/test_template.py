from promptpipe.prompts.template import PromptTemplate

def test_prompt_template_format():
    template = PromptTemplate("Hello {{ name }}, welcome to {{ place }}!")
    result = template.format(name="Alice", place="Wonderland")
    assert result == "Hello Alice, welcome to Wonderland!"

def test_prompt_template_invoke():
    template = PromptTemplate("Hello {{ name }}, welcome to {{ place }}!")
    result = template.invoke({"name": "Bob", "place": "the Matrix"})
    assert result == "Hello Bob, welcome to the Matrix!"
