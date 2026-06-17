import os
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

def get_llm(provider: str = "openai"):
    """
    Initializes and returns the language model based on the selected provider.
    Supported providers: 'openai', 'gemini'
    """
    provider = provider.lower().strip()
    
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set.")
        return ChatOpenAI(model="gpt-4o-mini", temperature=0)
        
    elif provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable is not set.")
        return ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
        
    elif provider == "ollama":
        model_name = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        return ChatOpenAI(
            model=model_name,
            openai_api_key="ollama",
            openai_api_base=base_url,
            temperature=0
        )
        
    else:
        raise ValueError(f"Unsupported model provider: {provider}. Use 'openai', 'gemini', or 'ollama'.")
