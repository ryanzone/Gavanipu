
# Gavanipu – System Architecture

## 1. High-Level Architecture

```mermaid
flowchart TB
    U["User / Patient"] --> UI["Gavanipu Frontend"]
    UI --> API["FastAPI Backend"]
    API --> ING["Document Ingestion"]
    ING --> DI["Document Intelligence Agent"]

    subgraph CORE["LangGraph Agentic AI System"]
        CO["Central Coordinator"]
        STATE[("Shared Agent State")]
        CP["Care Planning Agent"]
        VA["Validation Agent"]

        DI --> CO
        CO <--> STATE
        CO --> CP
        CP --> CO
        CO --> VA
        VA --> CO
    end

    subgraph LLM["LLM Infrastructure"]
        Q["Qwen / Llama"]
        INF["Ollama / vLLM"]
        Q --> INF
    end

    DI <--> INF
    CP <--> INF
    VA <--> INF

    VA --> VER["Verification Layer"]
    VER --> OUT["Patient Care Plan"]
    OUT --> API

    API <--> DB[("PostgreSQL")]
</mermaid>
```
