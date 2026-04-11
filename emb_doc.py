from typing import List
import chromadb
import ollama

#初始化数据库chromadb
chromadb_client = chromadb.HttpClient(host="localhost", port=8000)
chromadb_collection = chromadb_client.get_or_create_collection(name = "rag_learning")

#分块函数
def split_into_chunks(doc_file:str) -> List[str]:
    with open(doc_file,'r',encoding="utf-8") as file:
        content = file.read()
    return [chunk for chunk in content.split("\n\n")]

def embed_chunk(chunks:List[str]) -> List[float]:
    response = ollama.embed(
    model='qwen3-embedding:4b',
    input=chunks,
    )
    return response.embeddings

def save_embedding(chunks:List[str],embeddings:List[List[float]]) -> None:
    ids = [str(i) for i in range(len(chunks))]
    chromadb_collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids
    )

def run_update(doc):
    chunks = split_into_chunks(doc)
    embeddings = embed_chunk(chunks)

    save_embedding(chunks,embeddings)

if __name__ == "__main__":
    run_update("doc.md")

