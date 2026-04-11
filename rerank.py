from retrieve import get_retrieve_res
from emb_doc import embed_chunk
import numpy as np

res = get_retrieve_res("CloverCLC是谁")["documents"]
query_emb = embed_chunk(['CloverCLC是谁'])[0]
vector_a = np.array(query_emb)

# 计算点积
for i,chunk in enumerate(res[0]):
    list = []
    list.append(chunk)
    res = embed_chunk(list)[0]
    vector_b = np.array(res)
    result = np.dot(vector_a, vector_b)
    print(result)


