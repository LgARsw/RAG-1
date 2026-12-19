from fastapi import FastAPI
from rag_ai.main import search
app = FastAPI()
@app.get("/head")
async def root():
    qu = "подписка"
    top_k = 3
    search(qu, top_k)
    return {"qu":qu, "top_k":top_k}
