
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

## Agentic Flow

``` mermaid
sequenceDiagram
    actor User
    participant API as FastAPI
    participant DI as Document Intelligence Agent
    participant LG as LangGraph Coordinator
    participant CP as Care Planning Agent
    participant VA as Validation Agent

    User->>API: Upload healthcare documents
    API->>DI: Extract document information
    DI-->>LG: Structured patient data + sources
    LG->>CP: Request draft care plan
    CP-->>LG: Proposed care plan
    LG->>VA: Validate facts and references
    VA-->>LG: Validation results
    LG-->>API: Verified draft + warnings
    API-->>User: Care plan for clinician review

```
