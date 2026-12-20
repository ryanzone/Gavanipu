
# Gavanipu – System Architecture

## High-Level Architecture

```mermaid
flowchart TB
    U["User / Patient"] --> UI["Gavanipu Frontend"]
    UI --> API["FastAPI Backend"]
    API --> ING["Document Ingestion"]
    ING --> PARSE["PDF / Image Parser"]
    PARSE --> DI["Document Intelligence Agent"]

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
        MODEL["Qwen / Llama"]
        INF["Ollama / vLLM"]
        MODEL --> INF
    end

    DI <--> INF
    CP <--> INF
    VA <--> INF

    VA --> VER["Verification Layer"]
    VER --> OUT["Patient Care Plan"]
    OUT --> API

    API <--> DB[("PostgreSQL")]
```
