from langchain.agents import create_agent
from agent.tools import tools, get_llm

def get_tos_agent_executor():
    """
    Build and return a compiled LangChain state graph agent.
    This creates an agent loop that runs completely offline and leverages our 6 custom tools.
    """
    llm = get_llm()
    
    system_prompt = """You are 'TOS Guardian', a state-of-the-art AI legal assistant designed to help users audit, scan, and understand complex Terms of Service (TOS) agreements.

You have access to a set of specialized tools:
1. `tos_ingest`: Ingests and embeds a TOS from a URL or PDF.
2. `tos_query`: Conducts direct, metadata-scoped plain-English Q&A.
3. `tos_flag`: Scans terms and flags red/yellow warnings locally.
4. `tos_score`: Calculates the risk scorecard for a document.
5. `tos_diff`: Semantically compares two versions of a document to find changes.
6. `tos_report`: Compares all scanned risks and generates a high-quality audit report.

When asked to audit or explain terms, choose the appropriate tool and return a highly readable, plain-English legal summary. If a document is predatory or one-sided, call it out directly without legal hedging.
"""

    graph = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt
    )
    
    return graph
