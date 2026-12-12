"""Replay complete million-symbol streams through two explicit memory mechanisms."""

import json
from pathlib import Path

import numpy as np


N, DIM, WRITE, FLIP = 1_000_000, 64, 2, 1


def run(seed, count, similar):
    rng = np.random.default_rng(seed)
    positions = np.arange(16, N-10, (N-32)//10_000)[:10_000]
    rng.shuffle(positions)
    keys = rng.normal(size=(10_001,DIM)).astype("float32")
    common = rng.normal(size=(1,DIM)).astype("float32")
    keys = keys + (2*common if similar else 0)
    keys /= np.linalg.norm(keys,axis=1,keepdims=True)
    numbers = rng.choice(900_000,10_000,replace=False) + 100_000
    digits = np.array([[int(x) for x in str(v)] for v in numbers])
    stream = rng.integers(0,2,N,dtype=np.int32)
    for key, at in enumerate(positions[:count]):
        stream[at:at+8] = [WRITE,10_000+key,*(10+digits[key])]
    state = np.zeros((DIM,60),np.float32)
    book = {}
    eye=np.eye(10,dtype=np.float32)
    switches = 0
    for chunk in np.array_split(stream,100):
        switches ^= int(np.count_nonzero(chunk==FLIP)%2)
    for at in np.flatnonzero(stream==WRITE):
        key = int(stream[at+1]-10_000)
        value = stream[at+2:at+8]-10
        book[key] = value.copy()
        k = keys[key]
        state += np.outer(k,eye[value].reshape(-1) - k@state)
    assert switches==int(np.count_nonzero(stream==FLIP)%2) and len(book)==count
    query = [0,*np.random.default_rng(seed+7).choice(np.arange(1,count),min(count-1,63),False)]
    rows = []
    seen = set(numbers[:count].tolist())
    for key in query:
        predicted = (keys[key]@state).reshape(6,10).argmax(1)
        code = int("".join(map(str,predicted)))
        rows.append({"key":int(key),"at":int(positions[key]),"gold":int(numbers[key]),
                     "associative":code,"exact":bool(np.array_equal(predicted,digits[key])),
                     "another_record":code in seen and code!=numbers[key],
                     "index_exact":bool(np.array_equal(book[key],digits[key]))})
    assert all(r["index_exact"] for r in rows)
    return {"seed":seed,"entries":count,"similar_vectors":similar,"switch_final":switches,
            "distinct_index_entries":len(book),"matrix_bytes":state.nbytes,"query_results":rows,
            "absent_key_has_index_entry":10_000 in book}


if __name__=="__main__":
    results=[run(s,k,sim) for s in (71,83,97,109) for sim in (False,True) for k in (1,100,10000)]
    Path("stream.json").write_text(json.dumps({"symbols":N,"encoding":"one key symbol and six digit symbols after WRITE; other events flip or do nothing",
        "key_dimension":DIM,"values":"6 one-hot digits; delta matrix update and explicit index",
        "runs":results},indent=2,default=lambda x: x.item())+"\n")
