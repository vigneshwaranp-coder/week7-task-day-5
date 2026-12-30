# Client Summary - Enterprise Knowledge Assistant

## What it does
The assistant searches a controlled company document library, combines keyword and vector-style retrieval, reranks candidates, and returns an answer with source citations.

## Why faithfulness matters
A high faithfulness score means answer claims are supported by retrieved documents. It reduces unsupported policy statements and makes responses easier to audit. Faithfulness does not prove that the source document itself is current or correct; source governance is still essential.

## Safety and limitations
The API validates citations and falls back when evidence is missing. It protects `/ask` with an API key. The sample corpus is synthetic training data, not official policy. Local quality proxies are not a substitute for an approved RAGAS judge evaluation.
