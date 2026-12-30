import json
from pathlib import Path
import pytest
from src.pipeline import rrf_fuse, PipelineConfig, KnowledgeAssistant
from src.ingestion import ingest_corpus, load_chunks

ROOT=Path(__file__).resolve().parents[1]

def test_rrf_prefers_document_ranked_high_in_both_lists():
    fused=rrf_fuse([["a","b"],["b","a"]],k=60)
    assert fused[0]["id"] in {"a","b"} and len(fused)==2

def test_rrf_rejects_weight_length_mismatch():
    with pytest.raises(ValueError): rrf_fuse([["a"],["b"]],weights=[1.0])

def test_config_defaults_and_validation():
    cfg=PipelineConfig.from_dict({"use_bm25":True,"use_reranker":False,"top_k":5,"candidate_k":50})
    assert cfg.use_bm25 is True and cfg.top_k==5
    with pytest.raises(ValueError): PipelineConfig(top_k=10,candidate_k=5)

def test_config_rejects_unknown_key():
    with pytest.raises(ValueError): PipelineConfig.from_dict({"made_up":1})

def test_ingestion_second_run_skips_unchanged_files(tmp_path):
    data=tmp_path/"data"; data.mkdir()
    (data/"tiny.csv").write_text("department,year,policy_text\nHR,2026,Employees receive 12 casual leave days\n",encoding="utf-8")
    one=ingest_corpus(data,tmp_path/"index")
    two=ingest_corpus(data,tmp_path/"index")
    assert one["reindexed"]==1
    assert two["skipped"]==1 and two["reindexed"]==0

def test_csv_rows_are_indexed_as_text_chunks():
    ingest_corpus(ROOT/"data", ROOT/"index")
    chunks=load_chunks(ROOT/"index")
    assert any(c["metadata"]["doc_type"]=="csv" and "policy_text" in c["text"] for c in chunks)
