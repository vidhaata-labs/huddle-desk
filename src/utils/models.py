from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv

load_dotenv()

llm = ChatNVIDIA(model="nvidia/nemotron-3-ultra-550b-a55b",
                 temperature=0)

