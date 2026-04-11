from emb_doc import embed_chunk,chromadb_collection
from typing import List
import chromadb
import ollama

chromadb_client = chromadb.HttpClient(host="localhost", port=8000)
chromadb_collection = chromadb_client.get_or_create_collection(name = "rag_learning")

def get_retrieve_res(que:str):
    query = []
    query.append(que)
    query = embed_chunk(query)
    
    res = chromadb_collection.query(
        query_embeddings=query,
        n_results=5
    )
    return res

