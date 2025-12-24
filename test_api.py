from langchain_openai import ChatOpenAI

JENIYA_BASE_URL = "https://jeniya.top/v1"
JENIYA_API_KEY = "sk-oP1UBX5DQjEBiyUxeyOEEAhnV3ayG7RPx29wVMZcwCawPTIE"

llm = ChatOpenAI(
    model="gpt-4o",
    openai_api_key=JENIYA_API_KEY,
    openai_api_base=JENIYA_BASE_URL,
    temperature=0.7
)

resp = llm.invoke("你好，请回答我。")

print(resp)