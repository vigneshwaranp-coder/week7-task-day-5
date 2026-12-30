from fastapi.testclient import TestClient
from src.api import create_app

class FakeEngine:
    def __init__(self, hits=None): self.hits=hits if hits is not None else [{"id":"1","text":"Employees receive 12 casual leave days per calendar year.","score":0.8,"metadata":{"source":"hr_leave_policy_2026.pdf","page":1}}]
    def search(self, question, config=None): return self.hits
class GoodMockLLM:
    async def generate(self, question, contexts): return contexts[0]["snippet"]
class FakeCitationLLM:
    async def generate(self, question, contexts): return "The answer is 99 days [fake_policy.pdf, p.9]."
class BrokenLLM:
    async def generate(self, question, contexts): raise RuntimeError("mock LLM failure")

def test_health_endpoint_is_available():
    client=TestClient(create_app(engine=FakeEngine(),api_key="test"))
    assert client.get("/health").json()["status"]=="ok"

def test_ask_requires_api_key():
    client=TestClient(create_app(engine=FakeEngine(),api_key="test"))
    assert client.post("/ask",json={"question":"casual leave days"}).status_code==401

def test_ask_returns_answer_sources_and_confidence():
    client=TestClient(create_app(engine=FakeEngine(),llm=GoodMockLLM(),api_key="test"))
    response=client.post("/ask",headers={"X-API-Key":"test"},json={"question":"casual leave days"})
    data=response.json()
    assert response.status_code==200 and "[hr_leave_policy_2026.pdf, p.1]" in data["answer"]
    assert data["sources"][0]["file"]=="hr_leave_policy_2026.pdf" and 0<=data["confidence"]<=1

def test_no_results_returns_safe_fallback():
    client=TestClient(create_app(engine=FakeEngine([]),api_key="test"))
    response=client.post("/ask",headers={"X-API-Key":"test"},json={"question":"unknown topic"})
    assert response.status_code==200 and response.json()["sources"]==[]
    assert "don't have enough information" in response.json()["answer"]

def test_fake_citation_is_rejected_and_replaced():
    client=TestClient(create_app(engine=FakeEngine(),llm=FakeCitationLLM(),api_key="test"))
    response=client.post("/ask",headers={"X-API-Key":"test"},json={"question":"casual leave days"})
    data=response.json()
    assert "fake_policy" not in data["answer"]
    assert "[hr_leave_policy_2026.pdf, p.1]" in data["answer"]

def test_llm_failure_falls_back_to_retrieved_context():
    client=TestClient(create_app(engine=FakeEngine(),llm=BrokenLLM(),api_key="test"))
    response=client.post("/ask",headers={"X-API-Key":"test"},json={"question":"casual leave days"})
    assert response.status_code==200 and "12 casual leave days" in response.json()["answer"]
