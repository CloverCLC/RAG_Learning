import chromadb

from retrieve import get_retrieve_res
from emb_doc import embed_chunk
import numpy as np

chromadb_client = chromadb.HttpClient(host="localhost", port=8000)
chromadb_collection = chromadb_client.get_or_create_collection(name = "rag_learning")

def rag_it(q:str):
    res=get_retrieve_res(q)
    res_doc = res["documents"]
    res_ids = res["ids"]
    query_emb = embed_chunk([q])[0]
    vector_a = np.array(query_emb)
    useful =[]
    # 计算点积
    for i,id in enumerate(res_ids[0]):
        res = embed_chunk([res_doc[0][i]])[0]
        vector_b = np.array(res)
        result = np.dot(vector_a, vector_b)
        # print (result)
        if result > 0.5:
            useful.append(id)
    # print(useful)
    return chromadb_collection.get(ids=useful)["documents"]
if __name__ == "__main__":
    res = rag_it("CloverCLC是谁")
    for i,doc in enumerate(res):
        print(f"{[i]}{doc}")





