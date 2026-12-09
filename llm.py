import json, re
from langchain_openai import ChatOpenAI
from config import BASE_URL, MODEL, API_KEY, TEMPERATURE, MAX_TOKENS

llm = ChatOpenAI(model=MODEL, base_url=BASE_URL, api_key=API_KEY or "missing", temperature=TEMPERATURE, max_tokens=MAX_TOKENS)


def ask_json(prompt: str):
    text = llm.invoke(prompt).content
    m = re.search(r"(\[.*\]|\{.*\})", text, re.S)
    return json.loads(m.group(1)) if m else []
