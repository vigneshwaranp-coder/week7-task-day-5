from __future__ import annotations
from dataclasses import dataclass
from collections import Counter, defaultdict
import math, os, re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .ingestion import ingest_corpus, load_chunks

TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)
def tokenize(text): return TOKEN_RE.findall(str(text).lower())

@dataclass(frozen=True)
class PipelineConfig:
    use_bm25: bool = True
    use_reranker: bool = True
    top_k: int = 5
    candidate_k: int = 50
    use_query_rewriting: bool = False
    def __post_init__(self):
        if self.top_k < 1: raise ValueError("top_k must be >= 1")
        if self.candidate_k < self.top_k: raise ValueError("candidate_k must be >= top_k")
        if not isinstance(self.use_bm25, bool) or not isinstance(self.use_reranker, bool):
            raise TypeError("use_bm25 and use_reranker must be booleans")
    @classmethod
    def from_dict(cls, values):
        allowed = {"use_bm25", "use_reranker", "top_k", "candidate_k", "use_query_rewriting"}
        unknown = set(values) - allowed
        if unknown: raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**values)

def rrf_fuse(rankings, k=60, weights=None):
    if weights is None: weights = [1.0] * len(rankings)
    if len(weights) != len(rankings): raise ValueError("One weight is required per ranking")
    scores = defaultdict(float)
    for ranking, weight in zip(rankings, weights):
        for rank, item in enumerate(ranking, start=1):
            item_id = item["id"] if isinstance(item, dict) else item
            scores[item_id] += float(weight) / (k + rank)
    return sorted([{"id": key, "score": value} for key, value in scores.items()], key=lambda x: x["score"], reverse=True)

def rewrite_question(question):
    mapping = {"wfh": "work from home", "cl": "casual leave", "mfa": "multi-factor authentication", "po": "purchase order"}
    result = question
    for short, full in mapping.items(): result = re.sub(rf"\b{short}\b", full, result, flags=re.I)
    return [result, result + " policy requirements and approval", "company procedure and employee rules for " + result]

class KnowledgeAssistant:
    def __init__(self, project_root: str | Path, chunks=None, reranker=None):
        self.root = Path(project_root)
        self.data_dir = self.root / "data"
        self.index_dir = self.root / "index"
        if chunks is None:
            ingest_corpus(self.data_dir, self.index_dir)
            chunks = load_chunks(self.index_dir)
        self.chunks = chunks
        self.by_id = {item["id"]: item for item in chunks}
        self.reranker = reranker
        self.reranker_mode = "injected" if reranker is not None else "local_fallback"
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([item["text"] for item in chunks]) if chunks else None
        self.tokens = [tokenize(item["text"]) for item in chunks]
        self.avgdl = float(np.mean([len(t) for t in self.tokens])) if self.tokens else 0.0
        self.doc_freq = Counter(token for doc in self.tokens for token in set(doc))

    def _filtered(self, department=None):
        return [i for i, item in enumerate(self.chunks) if not department or item["metadata"].get("department", "").lower() == department.lower()]

    def _bm25(self, question, indices, top_k):
        query = tokenize(question); scores=[]; n=max(1,len(self.tokens)); k1=1.5; b=0.75
        for idx in indices:
            doc=self.tokens[idx]; tf=Counter(doc); dl=len(doc); score=0.0
            for term in query:
                freq=tf.get(term,0)
                if not freq: continue
                df=self.doc_freq.get(term,0)
                idf=math.log(1+(n-df+0.5)/(df+0.5))
                score += idf * (freq*(k1+1))/(freq+k1*(1-b+b*dl/max(self.avgdl,1)))
            if score>0: scores.append((score,idx))
        return [{"id":self.chunks[i]["id"],"score":float(s)} for s,i in sorted(scores,reverse=True)[:top_k]]

    def _vector(self, question, indices, top_k):
        if self.matrix is None: return []
        qv=self.vectorizer.transform([question]); vals=cosine_similarity(qv,self.matrix).ravel()
        return [{"id":self.chunks[i]["id"],"score":float(vals[i])} for i in sorted(indices,key=lambda i:vals[i],reverse=True)[:top_k] if vals[i]>0]

    def _rerank(self, question, candidates):
        if not candidates: return []
        texts=[self.by_id[x["id"]]["text"] for x in candidates]
        if self.reranker is not None:
            scores=np.asarray(self.reranker.predict([(question,t) for t in texts])).reshape(-1)
            self.reranker_mode="cross_encoder"
        else:
            q=set(tokenize(question)); scores=[]
            for text in texts:
                t=set(tokenize(text)); overlap=len(q&t)/max(1,len(q))
                phrase=0.15 if len(q)>1 and " ".join(tokenize(question)) in " ".join(tokenize(text)) else 0
                scores.append(overlap+phrase)
            scores=np.asarray(scores); self.reranker_mode="local_overlap_fallback"
        return sorted([{"id":item["id"],"score":float(score)} for item,score in zip(candidates,scores)],key=lambda x:x["score"],reverse=True)

    def search(self, question, config=None, department=None):
        config=config or PipelineConfig()
        indices=self._filtered(department)
        q_variants=rewrite_question(question) if config.use_query_rewriting else [question]
        candidate_k=max(config.candidate_k,config.top_k)
        rankings=[]
        for q in q_variants:
            vec=self._vector(q,indices,candidate_k)
            if config.use_bm25:
                bm=self._bm25(q,indices,candidate_k)
                rankings.append(rrf_fuse([bm,vec],k=60,weights=[0.5,0.5]))
            else:
                rankings.append(vec)
        fused=rrf_fuse(rankings,k=60) if len(rankings)>1 else rankings[0]
        candidates=fused[:candidate_k]
        if config.use_reranker: candidates=self._rerank(question,candidates)
        results=[]
        for item in candidates[:config.top_k]:
            chunk=self.by_id[item["id"]]
            results.append({**chunk,"score":item["score"]})
        return results

    def ask_contextual(self, question, config=None):
        hits=self.search(question,config=config)
        if not hits: return {"answer":"I don't have enough information in the available documents to answer that.","sources":[],"confidence":0.0}
        top=hits[0]; m=top["metadata"]
        citation=f"[{m['source']}, p.{m.get('page') or 1}]"
        answer=f"{top['text']} {citation}"
        sources=[{"file":h["metadata"]["source"],"page":h["metadata"].get("page") or 1,"snippet":h["text"]} for h in hits]
        confidence=float(max(0,min(0.99,top["score"]/(top["score"]+0.5))))
        return {"answer":answer,"sources":sources,"confidence":round(confidence,3)}
