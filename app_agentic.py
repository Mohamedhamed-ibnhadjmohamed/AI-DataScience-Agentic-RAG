"""Interface finale, distincte de l'interface baseline app.py."""
import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
os.environ.setdefault("CHROMA_PERSIST_DIRECTORY", str(ROOT / "database_agentic"))
from src.agent.enhanced import run_assistant
from src.llm_service import generate_rag_response

st.set_page_config(page_title="AI & Data Science | Assistant", page_icon="🧠", layout="wide")
st.title("Assistant IA & Data Science")
st.caption("RAG classique · Agentic RAG · Documents, SQLite et recherche Web")
with st.sidebar:
    st.header("Configuration")
    mode = st.radio("Architecture", ["Agentic RAG multi-sources", "Agentic RAG documents seuls", "RAG classique"])
    st.caption("Modèle : " + os.getenv("AGENT_LLM_MODEL" if mode != "RAG classique" else "LLM_MODEL", "qwen3:1.7b"))
    st.caption("Index : " + os.getenv("CHROMA_PERSIST_DIRECTORY", "database_agentic"))
    if st.button("Nouvelle conversation", use_container_width=True):
        st.session_state.pop("turns", None)
        st.rerun()
    st.info("Le mode agentique peut être lent. Les extraits Web ne sont pas vérifiés indépendamment.")
    st.warning("Ne saisissez pas de secrets ni de données personnelles. Les recherches Web peuvent sortir de votre ordinateur.")
if "turns" not in st.session_state:
    st.session_state.turns = []
if st.session_state.get("mode") != mode:
    st.session_state.turns = []
    st.session_state.mode = mode


def display(result):
    st.write(result.get("answer") or "Aucune réponse exploitable.")
    if result.get("status"):
        st.caption("Statut : " + result["status"] + " | " + str(result.get("stop_reason", "")))
    sources = result.get("sources") or []
    if sources:
        with st.expander(f"Sources réellement consultées ({len(sources)})"):
            for source in sources:
                st.json(source)
    else:
        st.caption("Aucune source obtenue.")
    if result.get("metrics"):
        metrics = result["metrics"]
        c1,c2,c3 = st.columns(3)
        c1.metric("Durée (s)", round(metrics.get("execution_time_s", 0), 1))
        c2.metric("Appels LLM", metrics.get("llm_calls", "N/D"))
        c3.metric("Outils exécutés", metrics.get("tool_calls_executed", "N/D"))
        with st.expander("Traçabilité, métriques et erreurs"):
            st.json({"tools": result.get("tools_used"), "metrics": metrics, "trace": result.get("trace"),
                     "observations": result.get("tool_results"), "errors": result.get("errors")})
    elif result.get("error"):
        st.warning(str(result["error"]))


for turn in st.session_state.turns:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        display(turn["result"])
if question := st.chat_input("Posez une question sur l’IA, le ML ou le NLP…", max_chars=2000):
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Recherche et génération en cours…"):
            try:
                if mode == "RAG classique":
                    result = generate_rag_response(question)
                else:
                    result = run_assistant(question, history=st.session_state.turns,
                                           document_only=mode == "Agentic RAG documents seuls")
            except Exception as exc:
                result = {"answer": "Échec technique. Vérifiez Ollama et la configuration de l'index.",
                          "error": type(exc).__name__, "sources": [], "status": "blocked"}
            display(result)
    st.session_state.turns.append({"question": question, "answer": result.get("answer"), "result": result})
