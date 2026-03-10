from langchain_community.chat_models import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

def get_llama3_model():
    # Attempting to use a local instance of LLaMA 3 via Ollama
    # which is a common and easy way to run LLaMA 3 locally
    return ChatOllama(model="llama3")

def invoke_llama3(system_prompt: str, user_prompt: str) -> str:
    """Convenience function for direct invocation."""
    llm = get_llama3_model()
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]
    response = llm.invoke(messages)
    return response.content
