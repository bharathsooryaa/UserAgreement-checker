import streamlit as st
import json
import pandas as pd
from datetime import datetime

# Setup page config first
st.set_page_config(
    page_title="TOS Guardian — Legal AI Auditor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

from config import GEMINI_API_KEY, LM_STUDIO_BASE_URL
from db.queries import get_documents, delete_document, get_clauses
from rag.ingestor import TOSIngestor
from agent.tools import tos_flag, tos_score, tos_query, tos_diff, tos_report, get_llm

# Premium Custom CSS Injection for Sleek Dark Mode & Harmonious Aesthetics
st.markdown("""
<style>
    /* Google Fonts import */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Plus+Jakarta+Sans:wght@300;400;500;600&display=swap');
    
    /* Main container and font styles */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    
    /* Sleek glowing buttons and controls */
    .stButton>button {
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.2);
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(99, 102, 241, 0.4);
        background: linear-gradient(135deg, #4f46e5 0%, #4338ca 100%);
    }
    
    /* Custom container designs (Cards) */
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: scale(1.02);
    }
    
    /* Risk Pill Badges */
    .badge-red {
        background-color: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.3);
        border-radius: 6px;
        padding: 3px 8px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
    }
    .badge-yellow {
        background-color: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.3);
        border-radius: 6px;
        padding: 3px 8px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
    }
    .badge-green {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 6px;
        padding: 3px 8px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
    }
    
    /* Custom glowing panel header */
    .glowing-header {
        background: linear-gradient(135deg, #1e1b4b 0%, #0f172a 100%);
        border: 1px solid rgba(99, 102, 241, 0.15);
        border-radius: 16px;
        padding: 2rem;
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
    }
    .glowing-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(99, 102, 241, 0.08) 0%, transparent 70%);
        pointer-events: none;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- SIDEBAR CONFIG -----------------
st.sidebar.markdown(
    "<h2 style='text-align: center; color: #6366f1;'>🛡️ TOS Guardian</h2>", 
    unsafe_allow_html=True
)
st.sidebar.markdown("---")

# LLM Status Indicator
st.sidebar.subheader("LLM Core Status")

active_gemini_key = GEMINI_API_KEY
if not active_gemini_key:
    if "gemini_api_key" in st.session_state and st.session_state["gemini_api_key"]:
        active_gemini_key = st.session_state["gemini_api_key"]

if active_gemini_key:
    st.sidebar.success("🟢 Google Gemini (Active)")
    st.sidebar.info("Model: `gemini-1.5-flash`")
    
    # Propagate the active API key to environment variables and configuration objects
    import os
    os.environ["GEMINI_API_KEY"] = active_gemini_key
    import config
    config.GEMINI_API_KEY = active_gemini_key
    import agent.tools
    agent.tools.GEMINI_API_KEY = active_gemini_key
    
    # Add a reset button to allow clearing the loaded key
    if st.sidebar.button("Clear API Key"):
        if "gemini_api_key" in st.session_state:
            del st.session_state["gemini_api_key"]
        os.environ["GEMINI_API_KEY"] = ""
        config.GEMINI_API_KEY = ""
        agent.tools.GEMINI_API_KEY = ""
        st.rerun()
else:
    st.sidebar.warning("🟡 Gemini Key Missing")
    entered_key = st.sidebar.text_input(
        "Enter Gemini API Key", 
        type="password", 
        placeholder="Paste your API key here...",
        help="Get a free key at https://aistudio.google.com/"
    )
    if entered_key:
        st.session_state["gemini_api_key"] = entered_key
        st.rerun()
        
    st.sidebar.info(f"Fallback Endpoint:\n`LM Studio (localhost:1234)`")
    st.sidebar.caption("Ensure your local LM Studio server is running with mistral or llama loaded.")

# Document Inventory
st.sidebar.subheader("Document Inventory")
documents = get_documents()

if not documents:
    st.sidebar.caption("No documents ingested yet. Go to 'Ingest & Parse' tab.")
else:
    for doc in documents:
        with st.sidebar.expander(f"📁 {doc['title']}"):
            st.write(f"**ID:** `{doc['doc_id']}`")
            st.write(f"**Source:** {doc['source_url'][:35]}...")
            st.write(f"**Ingested:** {doc['ingest_date'][:16]}")
            if st.button("🗑️ Delete", key=f"del_{doc['doc_id']}"):
                delete_document(doc["doc_id"])
                st.rerun()

# ----------------- APP BODY -----------------
# Glowing App Header
st.markdown("""
<div class='glowing-header'>
    <div style='display: flex; align-items: center; gap: 1rem;'>
        <span style='font-size: 3rem;'>🛡️</span>
        <div>
            <h1 style='margin: 0; background: linear-gradient(90deg, #818cf8 0%, #c084fc 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>TOS Guardian</h1>
            <p style='margin: 0.2rem 0 0 0; color: #94a3b8; font-size: 1.1rem;'>Autonomous consumer rights agent & terms auditor powered by LangChain.</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Tabs definitions
tab_ingest, tab_score, tab_chat, tab_diff, tab_report = st.tabs([
    "📥 Ingest & Parse",
    "🛡️ Risk Scorecard",
    "💬 Chat Assistant",
    "🔄 Semantic Diff",
    "📝 Legal Audit Report"
])

# ----------------- TAB 1: INGEST & PARSE -----------------
with tab_ingest:
    st.header("Upload or Scrape Terms of Service")
    st.markdown("Provide a website URL (we'll scrape the terms) or drop a PDF document to digest into our local vector database.")
    
    col_input, col_meta = st.columns([2, 1])
    
    with col_input:
        source_input = st.text_input(
            "TOS Link or PDF File Path",
            placeholder="e.g. https://www.spotify.com/us/legal/end-user-agreement/ or /home/user/document.pdf"
        )
        title_input = st.text_input(
            "Document Title",
            placeholder="e.g. Spotify Terms of Service 2026"
        )
    
    with col_meta:
        st.info("💡 **Scraping Note:**\nOur ingestor automatically extracts structural clauses and categorizes them into risk groups like *arbitration, data sharing, liability, intellectual property, unilateral changes, and termination* using custom chunking separators.")

    if st.button("🚀 Ingest & Process Document"):
        if not source_input.strip():
            st.error("Please enter a valid URL or path.")
        else:
            with st.spinner("Executing ingestion pipeline... Parsing document structure and generating offline embeddings..."):
                try:
                    ingestor = TOSIngestor()
                    doc_id = ingestor.ingest(source_input, title_input)
                    st.success(f"🎉 Successfully ingested! Document generated Unique ID: **`{doc_id}`**")
                    st.balloons()
                    st.rerun()
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")

# ----------------- TAB 2: RISK SCORECARD -----------------
with tab_score:
    st.header("TOS Risk Scorecard Scan")
    st.markdown("Scan an ingested TOS document to score consumer risk and flag dangerous clauses across 6 legal dimensions.")
    
    if not documents:
        st.warning("No documents available. Please ingest a Terms of Service document first.")
    else:
        # Create user friendly selector
        doc_options = {doc["title"]: doc["doc_id"] for doc in documents}
        selected_title = st.selectbox("Select Terms of Service Document", list(doc_options.keys()), key="score_sel")
        selected_doc_id = doc_options[selected_title]
        
        # Check if clauses are available
        clauses = get_clauses(selected_doc_id)
        
        if st.button("🛡️ Run Autonomous Legal Risk Scan"):
            with st.spinner("Agent scanning clauses, comparing with dark patterns, and classifying risk levels..."):
                try:
                    res_json = tos_flag(selected_doc_id)
                    res = json.loads(res_json)
                    st.success(f"Scan complete! Scanned {res['scanned_clauses']} potential clauses and flagged {res['flagged_clauses']} warnings.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Scanning failed: {e}")
                    
        # If clauses have been scanned, display metrics
        if clauses:
            is_unscanned = all(c["risk_level"] == "unclassified" for c in clauses if c["clause_type"] != "general")
            
            if is_unscanned:
                st.info("⚠️ This document has not been scanned for risk flags yet. Click the button above to run the scan.")
            else:
                score_json = tos_score(selected_doc_id)
                score_data = json.loads(score_json)
                
                # Visual grade card
                col_g1, col_g2, col_g3, col_g4 = st.columns(4)
                
                with col_g1:
                    bg_color = "#ef4444" if score_data["grade"] == "F" else ("#f59e0b" if score_data["grade"] in ["C", "D"] else "#10b981")
                    st.markdown(f"""
                    <div style='background: {bg_color}; border-radius: 12px; padding: 1.5rem; text-align: center; color: white;'>
                        <h3 style='margin: 0; font-size: 1.2rem; opacity: 0.9;'>OVERALL GRADE</h3>
                        <h1 style='margin: 0.5rem 0; font-size: 4rem; font-weight: 800;'>{score_data["grade"]}</h1>
                        <p style='margin: 0; font-size: 0.9rem;'>Score: {score_data["overall_score"]}/100</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                with col_g2:
                    st.markdown(f"""
                    <div class='metric-card'>
                        <h3 style='margin:0; font-size:1.1rem; color:#ef4444;'>🚫 RED FLAGS</h3>
                        <h1 style='margin:0.5rem 0; font-size:2.8rem;'>{score_data["flag_stats"]["red"]}</h1>
                        <p style='margin:0; font-size:0.8rem; color:#94a3b8;'>High immediate risk</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                with col_g3:
                    st.markdown(f"""
                    <div class='metric-card'>
                        <h3 style='margin:0; font-size:1.1rem; color:#f59e0b;'>⚠️ YELLOW FLAGS</h3>
                        <h1 style='margin:0.5rem 0; font-size:2.8rem;'>{score_data["flag_stats"]["yellow"]}</h1>
                        <p style='margin:0; font-size:0.8rem; color:#94a3b8;'>Moderate concerns</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                with col_g4:
                    st.markdown(f"""
                    <div class='metric-card'>
                        <h3 style='margin:0; font-size:1.1rem; color:#10b981;'>✅ GREEN FLAGS</h3>
                        <h1 style='margin:0.5rem 0; font-size:2.8rem;'>{score_data["flag_stats"]["green"]}</h1>
                        <p style='margin:0; font-size:0.8rem; color:#94a3b8;'>Standard / Safe terms</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("### Dimension Breakdown")
                st.write("Below are the graded scores of the 6 major legal risk dimensions. Click on a category to review the exact clauses flagged.")
                
                # Grid of dimensions
                dimensions_display = {
                    "arbitration": "⚖️ Forced Arbitration",
                    "data_sharing": "👤 Data Collection & Sharing",
                    "liability": "💸 Liability & Indemnity",
                    "ip_ownership": "🎨 Intellectual Property Rights",
                    "unilateral_changes": "🔧 Unilateral Term Changes",
                    "termination": "❌ Account Termination"
                }
                
                for key, display_name in dimensions_display.items():
                    score = score_data["dimension_scores"][key]
                    flags = score_data["dimension_flags"][key]
                    
                    with st.expander(f"{display_name} — Score: {score}/100 (Red={flags['red']}, Yellow={flags['yellow']})"):
                        dim_clauses = [c for c in clauses if c["clause_type"] == key]
                        if not dim_clauses:
                            st.write("No matching clauses found in this document category.")
                        else:
                            for idx, c in enumerate(dim_clauses):
                                risk = c["risk_level"]
                                if risk == "red":
                                    badge = "<span class='badge-red'>RED FLAG</span>"
                                elif risk == "yellow":
                                    badge = "<span class='badge-yellow'>YELLOW FLAG</span>"
                                elif risk == "green":
                                    badge = "<span class='badge-green'>GREEN</span>"
                                else:
                                    badge = "<span style='color: grey;'>Unclassified</span>"
                                    
                                st.markdown(f"""
                                <div style='background: rgba(15, 23, 42, 0.4); border: 1px solid rgba(255,255,255,0.05); border-radius: 8px; padding: 1rem; margin-bottom: 1rem;'>
                                    <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom: 0.5rem;'>
                                        <b style='color:#818cf8;'>Clause #{c["clause_index"]}</b>
                                        {badge}
                                    </div>
                                    <blockquote style='border-left: 3px solid #6366f1; padding-left: 10px; margin: 0.5rem 0; color: #e2e8f0; font-style: italic;'>
                                        "{c["clause_text"]}"
                                    </blockquote>
                                    {f"<p style='margin: 0.3rem 0; font-size: 0.9rem;'><b>Legal Issue:</b> {c['risk_reason']}</p>" if c['risk_reason'] else ""}
                                    {f"<p style='margin: 0.3rem 0; font-size: 0.9rem; color: #cbd5e1;'><b>User Impact:</b> {c['user_impact']}</p>" if c['user_impact'] else ""}
                                </div>
                                """, unsafe_allow_html=True)

# ----------------- TAB 3: CHAT ASSISTANT -----------------
with tab_chat:
    st.header("Chat with your Terms of Service")
    st.markdown("Ask natural, plain-English questions about the active document. The agent searches matching clauses and summarizes the legal effects.")
    
    if not documents:
        st.warning("No documents available. Please ingest a Terms of Service document first.")
    else:
        doc_options = {doc["title"]: doc["doc_id"] for doc in documents}
        selected_title = st.selectbox("Select Target Document", list(doc_options.keys()), key="chat_sel")
        selected_doc_id = doc_options[selected_title]
        
        question = st.text_input(
            "Ask a question...",
            placeholder="e.g. Does Spotify sell my data to advertisers? or Can I join a class action lawsuit?"
        )
        
        if st.button("🔍 Ask Guardian Agent"):
            if not question.strip():
                st.error("Please enter a question.")
            else:
                col_ans, col_cit = st.columns([1, 1])
                
                with col_ans:
                    st.subheader("Guardian Response")
                    with st.spinner("Analyzing semantic retrieval nodes and formulating plain English answer..."):
                        try:
                            answer = tos_query(selected_doc_id, question)
                            st.markdown(f"<div style='background: rgba(30, 41, 59, 0.5); border: 1px solid rgba(99,102,241,0.2); border-radius: 12px; padding: 1.5rem;'>{answer}</div>", unsafe_allow_html=True)
                        except Exception as e:
                            st.error(f"Error formulating response: {e}")
                            
                with col_cit:
                    st.subheader("Retrieved Clause Citations")
                    try:
                        # Fetch and show what retriever loaded
                        from rag.retriever import TOSRetriever
                        retriever = TOSRetriever(doc_id=selected_doc_id, k=4)
                        citations = retriever.invoke(question)
                        
                        for cit in citations:
                            st.markdown(f"""
                            <div style='background: rgba(15, 23, 42, 0.6); border: 1px solid rgba(255,255,255,0.05); border-radius: 8px; padding: 0.8rem; margin-bottom: 0.8rem;'>
                                <div style='display:flex; justify-content:space-between; margin-bottom:0.4rem;'>
                                    <span style='font-weight:bold; color:#818cf8;'>Clause {cit.metadata['clause_index']}</span>
                                    <span class='badge-yellow' style='font-size:0.75rem;'>Similarity: {cit.metadata['similarity']:.2f}</span>
                                </div>
                                <p style='font-size:0.85rem; color:#cbd5e1; margin:0;'>"{cit.page_content[:200]}..."</p>
                            </div>
                            """, unsafe_allow_html=True)
                    except Exception as e:
                        st.caption(f"Could not load matching citations. {e}")

# ----------------- TAB 4: SEMANTIC DIFF -----------------
with tab_diff:
    st.header("Semantic Document Compare")
    st.markdown("Upload or select two versions of a Terms of Service document (e.g. old vs new) to track structural additions, deletions, or semantic modifications.")
    
    if len(documents) < 2:
        st.warning("Semantic Comparison requires at least 2 ingested documents in the inventory. Ingest a second version under 'Ingest & Parse'.")
    else:
        doc_options = {doc["title"]: doc["doc_id"] for doc in documents}
        
        col_v1, col_v2 = st.columns(2)
        with col_v1:
            title_v1 = st.selectbox("Old Version (v1)", list(doc_options.keys()), index=0)
            id_v1 = doc_options[title_v1]
        with col_v2:
            title_v2 = st.selectbox("New Version (v2)", list(doc_options.keys()), index=min(1, len(doc_options)-1))
            id_v2 = doc_options[title_v2]
            
        if st.button("🔄 Execute Semantic Comparison"):
            with st.spinner("Analyzing cross-document embeddings... Mapping clauses and identifying modifications..."):
                try:
                    diff_json = tos_diff(id_v1, id_v2)
                    diff_data = json.loads(diff_json)
                    
                    if diff_data.get("status") == "error":
                        st.error(diff_data.get("message"))
                    else:
                        summary = diff_data["diff_summary"]
                        
                        # Counters
                        col_c1, col_c2, col_c3, col_c4 = st.columns(4)
                        col_c1.metric("Added Clauses", summary["added_count"])
                        col_c2.metric("Modified Clauses", summary["modified_count"])
                        col_c3.metric("Deleted Clauses", summary["deleted_count"])
                        col_c4.metric("Unchanged Clauses", summary["unchanged_count"])
                        
                        st.write("---")
                        
                        # List changes
                        col_ch1, col_ch2 = st.columns(2)
                        
                        with col_ch1:
                            st.subheader("🔴 Added & Modified Clauses (New Version)")
                            
                            # Added list
                            if diff_data["added"]:
                                st.write("**Newly Added Clauses:**")
                                for a in diff_data["added"]:
                                    st.markdown(f"""
                                    <div style='background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.25); border-radius: 8px; padding: 1rem; margin-bottom: 0.8rem;'>
                                        <b style='color:#10b981;'>[Added] New Clause #{a["clause_index"]}</b> <span style='font-size:0.75rem; color:grey;'>Category: {a.get("type","general")}</span>
                                        <p style='margin: 0.4rem 0 0 0; color:#cbd5e1; font-style:italic;'>"{a["text"]}"</p>
                                    </div>
                                    """, unsafe_allow_html=True)
                            
                            # Modified list
                            if diff_data["modified"]:
                                st.write("**Modified Clauses:**")
                                for m in diff_data["modified"]:
                                    st.markdown(f"""
                                    <div style='background: rgba(245, 158, 11, 0.08); border: 1px solid rgba(245, 158, 11, 0.25); border-radius: 8px; padding: 1rem; margin-bottom: 0.8rem;'>
                                        <div style='display:flex; justify-content:space-between;'>
                                            <b style='color:#f59e0b;'>[Modified] Clause #{m["clause_index_v2"]} (was #{m["clause_index_v1"]})</b>
                                            <span style='font-size:0.75rem; color:grey;'>Match: {m["similarity"]:.2%}</span>
                                        </div>
                                        <div style='display:flex; gap:10px; margin-top:0.4rem;'>
                                            <div style='flex:1; font-size:0.8rem; background:rgba(239, 68, 68, 0.05); padding: 5px; border-radius:4px; border-left:2px solid red;'>
                                                <b style='color:red;'>Old:</b> "{m["old_text"][:120]}..."
                                            </div>
                                            <div style='flex:1; font-size:0.8rem; background:rgba(16, 185, 129, 0.05); padding: 5px; border-radius:4px; border-left:2px solid green;'>
                                                <b style='color:green;'>New:</b> "{m["new_text"][:120]}..."
                                            </div>
                                        </div>
                                    </div>
                                    """, unsafe_allow_html=True)
                                    
                        with col_ch2:
                            st.subheader("⚪ Deleted Clauses (Old Version)")
                            if not diff_data["deleted"]:
                                st.write("No clauses were removed.")
                            else:
                                for d in diff_data["deleted"]:
                                    st.markdown(f"""
                                    <div style='background: rgba(239, 68, 68, 0.08); border: 1px solid rgba(239, 68, 68, 0.25); border-radius: 8px; padding: 1rem; margin-bottom: 0.8rem;'>
                                        <b style='color:#ef4444;'>[Deleted] Clause #{d["clause_index"]}</b> <span style='font-size:0.75rem; color:grey;'>Category: {d.get("type","general")}</span>
                                        <p style='margin: 0.4rem 0 0 0; color:#cbd5e1; font-style:italic;'>"{d["text"]}"</p>
                                    </div>
                                    """, unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Comparison failed: {e}")

# ----------------- TAB 5: LEGAL AUDIT REPORT -----------------
with tab_report:
    st.header("Generate Terms of Service Audit Report")
    st.markdown("Request a comprehensive, fully drafted legal audit report in markdown format. Ideal for archiving or sharing with other users.")
    
    if not documents:
        st.warning("No documents available. Please ingest a Terms of Service document first.")
    else:
        doc_options = {doc["title"]: doc["doc_id"] for doc in documents}
        selected_title = st.selectbox("Select Report Target", list(doc_options.keys()), key="rep_sel")
        selected_doc_id = doc_options[selected_title]
        
        if st.button("📄 Generate Audit Report"):
            with st.spinner("Formulating complete legal audit report..."):
                try:
                    report_content = tos_report(selected_doc_id)
                    st.markdown("### 🛡️ Generated TOS Audit Report")
                    
                    st.markdown(f"<div style='background: rgba(30, 41, 59, 0.4); border: 1px solid rgba(255,255,255,0.05); border-radius: 12px; padding: 2rem;'>{report_content}</div>", unsafe_allow_html=True)
                    
                    # Download button
                    st.download_button(
                        label="📥 Download Report as Markdown",
                        data=report_content,
                        file_name=f"TOS_Audit_Report_{selected_title.replace(' ', '_')}.md",
                        mime="text/markdown"
                    )
                except Exception as e:
                    st.error(f"Failed to generate report: {e}")
