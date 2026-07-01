from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import os
import shutil
import PyPDF2
from typing import List, Dict, Optional
import re
import logging
from datetime import datetime
import uuid
from collections import Counter, defaultdict

# Import summarization agent
from summarization_agent import summarization_agent, SummarizationAgent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Enclave")

# Add CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store everything in memory
all_sessions = {}

class Question(BaseModel):
    question: str
    top_k: int = 3
    language: str = "en"
    session_id: Optional[str] = None

class ExportRequest(BaseModel):
    session_id: str
    format: str

class SummarizeRequest(BaseModel):
    session_id: str
    length: Optional[str] = "medium"  # short, medium, long

def create_session(name="New Chat"):
    session_id = str(uuid.uuid4())[:8]
    all_sessions[session_id] = {
        "id": session_id,
        "name": name,
        "created_at": datetime.now().isoformat(),
        "messages": [],
        "documents": {},
        "chunks": []
    }
    return session_id

# Create default session
default_session = create_session("Default Chat")

# ========== SEARCH FUNCTION ==========
def search_documents(session_id, query, top_k=10):
    session = all_sessions.get(session_id)
    if not session or not session["chunks"]:
        return [], "No documents loaded"
    
    query_words = set(query.lower().split())
    scored = []
    
    for chunk in session["chunks"]:
        chunk_lower = chunk["text"].lower()
        score = sum(1 for word in query_words if word in chunk_lower)
        if score > 0:
            scored.append({
                "text": chunk["text"],
                "filename": chunk["filename"],
                "score": score
            })
    
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k], "Found matches"

# ========== SYNTHESIZE FUNCTION ==========
def synthesize_answer(question, search_results):
    if not search_results:
        return "I couldn't find relevant information to answer your question."
    
    docs = {}
    for r in search_results:
        filename = r.get("filename", "Unknown")
        if filename not in docs:
            docs[filename] = []
        docs[filename].append(r["text"])
    
    response_parts = []
    
    if any(word in question.lower() for word in ["each", "per", "every", "all", "one line", "one liner", "summary"]):
        for filename, chunks in docs.items():
            best = chunks[0] if chunks else "No content"
            clean = best.replace("[PAGE", "").replace("]", "").strip()
            if len(clean) > 250:
                clean = clean[:250] + "..."
            response_parts.append(f"📄 **{filename}**: {clean}")
    else:
        for filename, chunks in list(docs.items())[:3]:
            best = chunks[0] if chunks else "No content"
            clean = best.replace("[PAGE", "").replace("]", "").strip()
            if len(clean) > 300:
                clean = clean[:300] + "..."
            response_parts.append(f"From **{filename}**: {clean}")
    
    return "\n\n".join(response_parts) if response_parts else "No relevant information found."

# ========== INSIGHTS FUNCTION ==========
def get_chat_insights(session_id):
    session = all_sessions.get(session_id)
    if not session:
        return {"error": "Session not found"}
    
    messages = session.get("messages", [])
    questions = [m["content"] for m in messages if m["role"] == "user"]
    doc_names = list(session.get("documents", {}).keys())
    
    topic_keywords = {
        "AI/ML": ["ai", "artificial", "intelligence", "machine", "learning", "neural", "deep", "model"],
        "Security": ["security", "secure", "privacy", "data", "protection", "encryption", "auth"],
        "Deployment": ["deploy", "container", "docker", "kubernetes", "server", "cloud", "host"],
        "Architecture": ["architecture", "design", "system", "structure", "component", "service"],
        "Language": ["language", "translation", "translate", "multi", "lingual"],
        "Performance": ["speed", "fast", "performance", "efficient", "optimize", "load"]
    }
    
    topic_counts = {topic: 0 for topic in topic_keywords}
    all_text = " ".join(questions).lower()
    
    for topic, keywords in topic_keywords.items():
        for keyword in keywords:
            if keyword in all_text:
                topic_counts[topic] += 1
    
    question_types = {"What": 0, "How": 0, "Why": 0, "Other": 0}
    for q in questions:
        q_lower = q.lower()
        if q_lower.startswith("what"):
            question_types["What"] += 1
        elif q_lower.startswith("how"):
            question_types["How"] += 1
        elif q_lower.startswith("why"):
            question_types["Why"] += 1
        else:
            question_types["Other"] += 1
    
    day_counts = defaultdict(int)
    for m in messages:
        try:
            day = datetime.fromisoformat(m["timestamp"]).strftime("%a")
            day_counts[day] += 1
        except:
            pass
    
    days_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    activity = {day: day_counts.get(day, 0) for day in days_order}
    
    confidence_over_time = []
    for m in messages:
        if m["role"] == "assistant" and m.get("metadata", {}).get("confidence"):
            confidence_over_time.append({
                "time": m["timestamp"],
                "confidence": m["metadata"]["confidence"]
            })
    
    return {
        "total_questions": len(questions),
        "total_messages": len(messages),
        "documents": doc_names,
        "document_count": len(doc_names),
        "topics": topic_counts,
        "question_types": question_types,
        "activity": activity,
        "confidence_over_time": confidence_over_time,
        "top_questions": questions[-5:] if questions else []
    }

# ========== EXPORT FUNCTIONS ==========
async def export_pdf(chat_name, messages):
    from fpdf import FPDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, f"Enclave Chat: {chat_name}", ln=True)
    pdf.set_font("Arial", "", 12)
    pdf.ln(10)
    
    for m in messages:
        role = "User" if m["role"] == "user" else "Assistant"
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, f"{role}:", ln=True)
        pdf.set_font("Arial", "", 11)
        content = m["content"]
        pdf.multi_cell(0, 6, content)
        if m.get("metadata", {}).get("confidence"):
            pdf.set_font("Arial", "I", 9)
            pdf.cell(0, 5, f"Confidence: {m['metadata']['confidence']}%", ln=True)
        pdf.ln(3)
    
    pdf_path = f"/tmp/{chat_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    pdf.output(pdf_path)
    return FileResponse(pdf_path, filename=f"{chat_name}.pdf")

async def export_markdown(chat_name, messages):
    md_content = f"# Enclave Chat: {chat_name}\n\n"
    md_content += f"*Exported on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n\n---\n\n"
    
    for m in messages:
        role = "👤 User" if m["role"] == "user" else "🤖 Assistant"
        md_content += f"### {role}\n\n"
        md_content += f"{m['content']}\n\n"
        if m.get("metadata", {}).get("confidence"):
            md_content += f"*Confidence: {m['metadata']['confidence']}%*\n\n"
        md_content += "---\n\n"
    
    md_path = f"/tmp/{chat_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    with open(md_path, "w") as f:
        f.write(md_content)
    return FileResponse(md_path, filename=f"{chat_name}.md")

async def export_text(chat_name, messages):
    txt_content = f"ENCLAVE CHAT: {chat_name}\n"
    txt_content += f"Exported on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    txt_content += "=" * 50 + "\n\n"
    
    for m in messages:
        role = "User" if m["role"] == "user" else "Assistant"
        txt_content += f"[{role}]\n{m['content']}\n"
        if m.get("metadata", {}).get("confidence"):
            txt_content += f"Confidence: {m['metadata']['confidence']}%\n"
        txt_content += "-" * 30 + "\n"
    
    txt_path = f"/tmp/{chat_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(txt_path, "w") as f:
        f.write(txt_content)
    return FileResponse(txt_path, filename=f"{chat_name}.txt")

# ========== SUMMARIZATION ENDPOINT ==========
@app.post("/summarize")
async def summarize_chat(summarize_req: SummarizeRequest):
    """Generate summary of a chat conversation using AI"""
    session = all_sessions.get(summarize_req.session_id)
    if not session:
        return {"error": "Session not found"}
    
    messages = session.get("messages", [])
    if not messages:
        return {"error": "No messages to summarize"}
    
    # Use the summarization agent
    result = summarization_agent.summarize_chat(messages)
    
    # Add chat name
    result["chat_name"] = session.get("name", "Chat")
    result["session_id"] = summarize_req.session_id
    
    return result

# ========== API ENDPOINTS ==========

@app.get("/", response_class=HTMLResponse)
async def home():
    # This will be replaced with the full HTML
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Enclave - Secure Knowledge Swarm</title>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
                background: #f0f2f5;
                height: 100vh;
                overflow: hidden;
                color: #1a1a1a;
            }
            
            /* ===== RAINBOW ANIMATIONS ===== */
            @keyframes rainbow {
                0% { background-position: 0% 50%; }
                50% { background-position: 100% 50%; }
                100% { background-position: 0% 50%; }
            }
            
            @keyframes rainbow-border {
                0% { border-color: #ff6b6b; }
                17% { border-color: #ffd93d; }
                33% { border-color: #6bcb77; }
                50% { border-color: #4d96ff; }
                67% { border-color: #9b59b6; }
                83% { border-color: #ff6b6b; }
                100% { border-color: #ff6b6b; }
            }
            
            @keyframes rainbow-shadow {
                0% { box-shadow: 0 4px 20px rgba(255,107,107,0.3); }
                17% { box-shadow: 0 4px 20px rgba(255,217,61,0.3); }
                33% { box-shadow: 0 4px 20px rgba(107,203,119,0.3); }
                50% { box-shadow: 0 4px 20px rgba(77,150,255,0.3); }
                67% { box-shadow: 0 4px 20px rgba(155,89,182,0.3); }
                83% { box-shadow: 0 4px 20px rgba(255,107,107,0.3); }
                100% { box-shadow: 0 4px 20px rgba(255,107,107,0.3); }
            }
            
            @keyframes rainbow-text {
                0% { color: #ff6b6b; }
                17% { color: #ffd93d; }
                33% { color: #6bcb77; }
                50% { color: #4d96ff; }
                67% { color: #9b59b6; }
                83% { color: #ff6b6b; }
                100% { color: #ff6b6b; }
            }
            
            @keyframes popIn {
                from { opacity: 0; transform: scale(0.95) translateY(10px); }
                to { opacity: 1; transform: scale(1) translateY(0); }
            }
            
            @keyframes fadeInUp {
                from { opacity: 0; transform: translateY(10px); }
                to { opacity: 1; transform: translateY(0); }
            }
            
            @keyframes bounce {
                0%, 60%, 100% { transform: translateY(0); }
                30% { transform: translateY(-6px); }
            }
            
            .rainbow-bg-hover {
                transition: all 0.4s ease;
            }
            .rainbow-bg-hover:hover {
                background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
                color: white !important;
                transform: scale(1.02);
                box-shadow: 0 4px 20px rgba(0,0,0,0.15);
            }
            
            .rainbow-border-hover {
                transition: all 0.4s ease;
                border: 2px solid #e5e5e5;
            }
            .rainbow-border-hover:hover {
                border: 2px solid transparent;
                background-image: linear-gradient(white, white), 
                                  linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-origin: padding-box, border-box;
                background-clip: padding-box, border-box;
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
                transform: scale(1.02);
                box-shadow: 0 4px 20px rgba(0,0,0,0.1);
            }
            
            .rainbow-btn {
                transition: all 0.4s ease;
                position: relative;
                overflow: hidden;
            }
            .rainbow-btn::before {
                content: '';
                position: absolute;
                top: 0;
                left: 0;
                right: 0;
                bottom: 0;
                background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-size: 300% 100%;
                opacity: 0;
                transition: opacity 0.5s ease;
                border-radius: inherit;
                z-index: 0;
            }
            .rainbow-btn:hover::before {
                opacity: 1;
                animation: rainbow 3s ease infinite;
            }
            .rainbow-btn:hover {
                transform: scale(1.05);
                box-shadow: 0 4px 25px rgba(0,0,0,0.2);
                color: white !important;
            }
            .rainbow-btn .btn-text {
                position: relative;
                z-index: 1;
            }
            .rainbow-btn:active {
                transform: scale(0.96);
            }
            
            /* ===== APP ===== */
            .app-container { display: flex; height: 100vh; }
            
            /* ===== SIDEBAR ===== */
            .sidebar {
                width: 280px;
                background: #ffffff;
                border-right: 1px solid #e5e5e5;
                display: flex;
                flex-direction: column;
                flex-shrink: 0;
                overflow: hidden;
            }
            
            .sidebar-header {
                padding: 20px 20px 16px;
                border-bottom: 1px solid #f0f0f0;
            }
            .sidebar-header .logo { font-size: 1.2em; font-weight: 700; display: flex; align-items: center; gap: 8px; transition: all 0.4s; }
            .sidebar-header .logo:hover { animation: rainbow-text 2s ease infinite; }
            .sidebar-header .logo span { background: #1a1a1a; color: white; padding: 1px 8px; border-radius: 4px; font-size: 0.5em; transition: all 0.4s; }
            .sidebar-header .logo:hover span { background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b); background-size: 300% 100%; animation: rainbow 3s ease infinite; }
            .sidebar-header .subtitle { font-size: 0.7em; color: #888; margin-top: 4px; transition: all 0.4s; }
            .sidebar-header .subtitle:hover { animation: rainbow-text 2s ease infinite; }
            
            .sidebar-actions { padding: 16px 20px; border-bottom: 1px solid #f0f0f0; }
            .add-source-btn {
                width: 100%; padding: 10px; background: #1a1a1a; border: none; border-radius: 8px;
                color: white; font-weight: 500; font-size: 0.85em; cursor: pointer;
                font-family: 'Inter', sans-serif; display: flex; align-items: center; justify-content: center; gap: 8px;
                transition: all 0.4s ease;
            }
            .add-source-btn:hover {
                background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
                transform: scale(1.03);
                box-shadow: 0 4px 20px rgba(0,0,0,0.2);
            }
            
            .chat-list {
                flex: 1;
                overflow-y: auto;
                padding: 12px 16px;
            }
            .chat-list::-webkit-scrollbar { width: 4px; }
            .chat-list::-webkit-scrollbar-thumb { background: #d0d0d0; border-radius: 4px; }
            
            .chat-item {
                padding: 12px 14px;
                border-radius: 8px;
                margin-bottom: 4px;
                cursor: pointer;
                transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
                border: 1px solid transparent;
            }
            .chat-item:hover {
                background: #f5f5f5;
                border-color: #e5e5e5;
                transform: translateX(6px);
            }
            .chat-item.active {
                background: #f0f0f0;
                border-color: #1a1a1a;
            }
            .chat-item.active:hover {
                border-color: transparent;
                background-image: linear-gradient(#f0f0f0, #f0f0f0), 
                                  linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-origin: padding-box, border-box;
                background-clip: padding-box, border-box;
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
            }
            .chat-item .name { font-size: 0.85em; font-weight: 500; }
            .chat-item .meta { font-size: 0.65em; color: #999; margin-top: 2px; display: flex; gap: 8px; flex-wrap: wrap; }
            .chat-item .meta .badge { background: #e3f2fd; padding: 0 8px; border-radius: 10px; color: #1565c0; }
            .chat-item .meta .doc-badge { background: #e8f5e9; padding: 0 8px; border-radius: 10px; color: #2e7d32; }
            .chat-item .doc-list { font-size: 0.6em; color: #666; margin-top: 4px; display: flex; flex-wrap: wrap; gap: 4px; }
            .chat-item .doc-list .doc-name { background: #f0f0f0; padding: 1px 6px; border-radius: 3px; }
            .chat-item .delete-btn {
                float: right; background: none; border: none; color: #bbb; cursor: pointer; opacity: 0;
                transition: all 0.4s;
            }
            .chat-item:hover .delete-btn { opacity: 1; }
            .chat-item .delete-btn:hover {
                color: #ff6b6b;
                transform: scale(1.3) rotate(90deg);
            }
            
            /* ===== CHAT PANEL ===== */
            .chat-panel {
                flex: 1;
                display: flex;
                flex-direction: column;
                background: #fafafa;
                min-width: 0;
            }
            
            .chat-header {
                padding: 16px 24px;
                border-bottom: 1px solid #f0f0f0;
                background: #ffffff;
                display: flex;
                align-items: center;
                justify-content: space-between;
            }
            .chat-header .title { font-size: 0.9em; font-weight: 500; }
            .chat-header .actions button {
                background: none; border: 1px solid #e5e5e5; border-radius: 6px;
                padding: 5px 12px; font-size: 0.7em; cursor: pointer;
                font-family: 'Inter', sans-serif; transition: all 0.4s ease;
            }
            .chat-header .actions button:hover {
                background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
                color: white !important;
                border-color: transparent;
                transform: translateY(-2px);
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            }
            
            .sources-toggle { display: none; background: none; border: none; font-size: 1.2em; cursor: pointer; padding: 4px 8px; }
            
            .upload-area { display: none; padding: 12px 24px; background: white; border-bottom: 1px solid #f0f0f0; }
            .upload-area.visible { display: block; }
            .drop-zone {
                border: 2px dashed #d0d0d0; border-radius: 8px; padding: 16px;
                text-align: center; cursor: pointer; transition: all 0.4s ease; background: #fafafa;
            }
            .drop-zone:hover {
                border-color: transparent;
                background-image: linear-gradient(#fafafa, #fafafa), 
                                  linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-origin: padding-box, border-box;
                background-clip: padding-box, border-box;
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
                transform: scale(1.005);
            }
            .drop-zone .text { font-size: 0.8em; color: #555; }
            .drop-zone .sub { font-size: 0.65em; color: #bbb; margin-top: 3px; }
            .drop-zone input[type="file"] { display: none; }
            .uploaded-files { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; justify-content: center; }
            .file-chip {
                background: #f0f0f0; padding: 3px 10px; border-radius: 3px; font-size: 0.7em; display: flex; align-items: center; gap: 5px;
                transition: all 0.4s;
            }
            .file-chip:hover {
                background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
                color: white;
                transform: scale(1.05);
            }
            .file-chip .remove { cursor: pointer; color: #bbb; font-weight: bold; transition: all 0.4s; }
            .file-chip .remove:hover { color: #ff6b6b; transform: scale(1.3) rotate(90deg); }
            .upload-btn {
                background: #1a1a1a; color: white; border: none; padding: 5px 16px; border-radius: 4px;
                font-size: 0.7em; cursor: pointer; font-family: 'Inter', sans-serif; margin-top: 6px;
                transition: all 0.4s ease;
            }
            .upload-btn:hover {
                background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
                transform: scale(1.05);
                box-shadow: 0 4px 15px rgba(0,0,0,0.15);
            }
            #uploadStatus { font-size: 0.7em; margin-top: 6px; color: #555; }
            
            .chat-messages {
                flex: 1;
                overflow-y: auto;
                padding: 20px 24px;
                display: flex;
                flex-direction: column;
                gap: 12px;
            }
            .chat-messages::-webkit-scrollbar { width: 4px; }
            .chat-messages::-webkit-scrollbar-thumb { background: #d0d0d0; border-radius: 4px; }
            
            .message {
                max-width: 80%;
                padding: 12px 18px;
                border-radius: 12px;
                animation: fadeInUp 0.4s ease;
                line-height: 1.6;
                font-size: 0.88em;
                transition: all 0.4s ease;
            }
            .message:hover { transform: scale(1.01); }
            @keyframes fadeInUp { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
            .message.user {
                align-self: flex-end; background: #1a1a1a; color: white;
            }
            .message.user:hover {
                background: linear-gradient(90deg, #2d2d2d, #1a1a1a, #2d2d2d);
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
            }
            .message.assistant {
                align-self: flex-start; background: white; border: 1px solid #e5e5e5; color: #1a1a1a;
            }
            .message.assistant:hover {
                border-color: transparent;
                background-image: linear-gradient(white, white),
                                  linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-origin: padding-box, border-box;
                background-clip: padding-box, border-box;
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
            }
            .message .time { font-size: 0.6em; opacity: 0.4; margin-top: 4px; display: block; }
            .message .confidence {
                margin-top: 6px; font-size: 0.7em; display: flex; align-items: center; gap: 8px;
            }
            .confidence-bar { height: 2px; border-radius: 1px; background: #e5e5e5; flex: 1; overflow: hidden; }
            .confidence-bar .fill { height: 100%; border-radius: 1px; transition: width 0.8s ease; }
            .message .sources { margin-top: 6px; font-size: 0.7em; opacity: 0.5; }
            .message .docs { margin-top: 4px; font-size: 0.65em; color: #666; }
            
            .empty-state {
                flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center; color: #999;
            }
            .empty-state .icon { font-size: 2.5em; margin-bottom: 12px; opacity: 0.3; }
            .empty-state .title { font-size: 1em; font-weight: 500; color: #555; }
            .empty-state .sub { font-size: 0.8em; color: #bbb; margin-top: 4px; }
            
            .chat-input {
                padding: 12px 24px;
                background: white;
                border-top: 1px solid #f0f0f0;
                display: flex;
                gap: 10px;
                align-items: center;
            }
            .chat-input input {
                flex: 1; padding: 10px 16px; border: 1px solid #e5e5e5; border-radius: 8px;
                font-size: 0.85em; outline: none; font-family: 'Inter', sans-serif; background: #fafafa;
                transition: all 0.4s ease;
            }
            .chat-input input:focus {
                border-color: transparent;
                background-image: linear-gradient(white, white),
                                  linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-origin: padding-box, border-box;
                background-clip: padding-box, border-box;
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
                box-shadow: 0 0 20px rgba(0,0,0,0.05);
            }
            .chat-input select {
                padding: 8px 12px; border: 1px solid #e5e5e5; border-radius: 6px;
                background: #fafafa; font-size: 0.7em; font-family: 'Inter', sans-serif; cursor: pointer;
                transition: all 0.4s ease;
            }
            .chat-input select:hover {
                border-color: transparent;
                background-image: linear-gradient(#fafafa, #fafafa),
                                  linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-origin: padding-box, border-box;
                background-clip: padding-box, border-box;
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
            }
            .chat-input .send-btn {
                padding: 10px 28px; background: #1a1a1a; color: white; border: none; border-radius: 8px;
                font-weight: 600; font-size: 0.85em; cursor: pointer; font-family: 'Inter', sans-serif;
                transition: all 0.4s ease;
                position: relative;
                overflow: hidden;
            }
            .chat-input .send-btn::before {
                content: '';
                position: absolute;
                top: 0;
                left: 0;
                right: 0;
                bottom: 0;
                background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-size: 300% 100%;
                opacity: 0;
                transition: opacity 0.5s ease;
                border-radius: inherit;
                z-index: 0;
            }
            .chat-input .send-btn:hover::before {
                opacity: 1;
                animation: rainbow 3s ease infinite;
            }
            .chat-input .send-btn:hover {
                transform: scale(1.05);
                box-shadow: 0 4px 25px rgba(0,0,0,0.2);
                color: white;
            }
            .chat-input .send-btn .btn-text { position: relative; z-index: 1; }
            .chat-input .send-btn:active { transform: scale(0.96); }
            .chat-input .send-btn:disabled { opacity: 0.4; cursor: not-allowed; transform: none !important; }
            
            .typing-indicator { display: inline-flex; gap: 4px; padding: 4px 0; }
            .typing-indicator span {
                width: 5px; height: 5px; border-radius: 50%;
                background: #bbb;
                animation: bounce 1.4s infinite;
                transition: all 0.4s;
            }
            .typing-indicator span:nth-child(2) { animation-delay: 0.2s; }
            .typing-indicator span:nth-child(3) { animation-delay: 0.4s; }
            .typing-indicator:hover span {
                background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite, bounce 1.4s infinite;
            }
            
            /* ===== TOOLS PANEL ===== */
            .tools-panel {
                width: 280px;
                background: #ffffff;
                border-left: 1px solid #e5e5e5;
                display: flex;
                flex-direction: column;
                flex-shrink: 0;
                overflow-y: auto;
                padding: 20px 16px;
            }
            .tools-panel::-webkit-scrollbar { width: 4px; }
            .tools-panel::-webkit-scrollbar-thumb { background: #d0d0d0; border-radius: 4px; }
            
            .tools-section { margin-bottom: 20px; }
            .tools-section .section-title {
                font-size: 0.65em;
                font-weight: 600;
                color: #999;
                text-transform: uppercase;
                letter-spacing: 0.5px;
                margin-bottom: 8px;
                transition: all 0.4s;
            }
            .tools-section .section-title:hover { animation: rainbow-text 2s ease infinite; }
            
            .tool-card {
                padding: 12px 14px;
                border: 1px solid #f0f0f0;
                border-radius: 8px;
                margin-bottom: 6px;
                cursor: pointer;
                transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
                background: #fafafa;
            }
            .tool-card:hover {
                border-color: transparent;
                background-image: linear-gradient(#fafafa, #fafafa),
                                  linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-origin: padding-box, border-box;
                background-clip: padding-box, border-box;
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
                transform: translateX(6px) scale(1.01);
                box-shadow: 0 4px 20px rgba(0,0,0,0.08);
            }
            .tool-card .tool-icon { font-size: 1.1em; }
            .tool-card .tool-name { font-size: 0.8em; font-weight: 500; margin-top: 2px; }
            .tool-card .tool-desc { font-size: 0.65em; color: #999; margin-top: 2px; }
            
            .tools-footer {
                margin-top: auto;
                border-top: 1px solid #f0f0f0;
                padding-top: 16px;
                font-size: 0.6em;
                color: #bbb;
                text-align: center;
                transition: all 0.4s;
            }
            .tools-footer:hover { animation: rainbow-text 2s ease infinite; }
            
            /* ===== INSIGHTS PANEL ===== */
            .insights-overlay {
                display: none;
                position: fixed;
                top: 0; left: 0; right: 0; bottom: 0;
                background: rgba(0,0,0,0.3);
                z-index: 1999;
            }
            .insights-overlay.show { display: block; }
            
            .insights-panel {
                display: none;
                position: fixed;
                top: 0;
                right: 0;
                width: 420px;
                height: 100vh;
                background: white;
                box-shadow: -4px 0 30px rgba(0,0,0,0.1);
                z-index: 2000;
                padding: 24px;
                overflow-y: auto;
                animation: slideIn 0.3s ease;
            }
            @keyframes slideIn {
                from { opacity: 0; transform: translateX(20px); }
                to { opacity: 1; transform: translateX(0); }
            }
            .insights-panel.show { display: block; }
            .insights-panel::-webkit-scrollbar { width: 4px; }
            .insights-panel::-webkit-scrollbar-thumb { background: #d0d0d0; border-radius: 4px; }
            
            .insights-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 20px;
                padding-bottom: 12px;
                border-bottom: 1px solid #f0f0f0;
            }
            .insights-header h2 { font-size: 1.1em; font-weight: 600; }
            .insights-close {
                background: none; border: none; font-size: 1.2em; cursor: pointer; color: #bbb;
                transition: all 0.4s ease;
            }
            .insights-close:hover {
                color: #ff6b6b;
                transform: rotate(90deg) scale(1.2);
            }
            
            .insight-item {
                padding: 12px 0;
                border-bottom: 1px solid #f5f5f5;
                transition: all 0.4s;
            }
            .insight-item:hover { transform: translateX(4px); }
            .insight-item:last-child { border-bottom: none; }
            .insight-item .label { font-size: 0.7em; color: #999; }
            .insight-item .value { font-size: 0.9em; font-weight: 500; margin-top: 2px; }
            
            .topic-bar {
                height: 20px;
                background: #f0f0f0;
                border-radius: 4px;
                margin-top: 4px;
                overflow: hidden;
            }
            .topic-bar .fill {
                height: 100%;
                border-radius: 4px;
                transition: width 0.5s ease;
            }
            
            .activity-grid {
                display: grid;
                grid-template-columns: repeat(7, 1fr);
                gap: 4px;
                margin-top: 8px;
            }
            .activity-day {
                text-align: center;
                padding: 6px 0;
                border-radius: 4px;
                background: #f0f0f0;
                font-size: 0.6em;
                transition: all 0.4s;
            }
            .activity-day:hover {
                transform: scale(1.1);
                background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
                color: white;
            }
            .activity-day .day { font-weight: 500; }
            .activity-day .count { font-size: 0.7em; color: #999; }
            .activity-day.high { background: #4d96ff; color: white; }
            .activity-day.medium { background: #6bcb77; color: white; }
            .activity-day.low { background: #ffd93d; }
            .activity-day.high:hover,
            .activity-day.medium:hover,
            .activity-day.low:hover {
                background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
                color: white;
            }
            
            /* ===== POPUP ===== */
            .overlay {
                display: none;
                position: fixed;
                top: 0; left: 0; right: 0; bottom: 0;
                background: rgba(0,0,0,0.3);
                backdrop-filter: blur(8px);
                z-index: 9999;
                justify-content: center;
                align-items: center;
            }
            .overlay.show { display: flex; }
            .popup {
                background: white;
                border-radius: 16px;
                max-width: 520px;
                width: 90%;
                padding: 36px 40px 32px;
                box-shadow: 0 24px 64px rgba(0,0,0,0.15);
                animation: popIn 0.3s ease;
                position: relative;
            }
            .popup-close {
                position: absolute; top: 14px; right: 18px;
                background: none; border: none; font-size: 1.2em; cursor: pointer; color: #bbb;
                transition: all 0.4s ease;
            }
            .popup-close:hover {
                color: #ff6b6b;
                transform: rotate(90deg) scale(1.2);
            }
            .popup-icon { font-size: 2.5em; display: block; margin-bottom: 10px; transition: all 0.4s; }
            .popup-icon:hover { animation: rainbow-shadow 2s ease infinite; }
            .popup-title { font-size: 1.3em; font-weight: 700; margin-bottom: 4px; transition: all 0.4s; }
            .popup-title:hover { animation: rainbow-text 2s ease infinite; }
            .popup-sub { font-size: 0.85em; color: #888; margin-bottom: 18px; line-height: 1.5; transition: all 0.4s; }
            .popup-sub:hover { animation: rainbow-text 2s ease infinite; }
            .popup-input-group { display: flex; flex-direction: column; gap: 10px; margin-bottom: 16px; }
            .popup-input-group input {
                padding: 10px 14px; border: 1px solid #e5e5e5; border-radius: 8px;
                font-size: 0.9em; font-family: 'Inter', sans-serif; outline: none; background: #fafafa;
                transition: all 0.4s ease;
            }
            .popup-input-group input:focus {
                border-color: transparent;
                background-image: linear-gradient(white, white),
                                  linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-origin: padding-box, border-box;
                background-clip: padding-box, border-box;
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
                box-shadow: 0 0 20px rgba(0,0,0,0.05);
            }
            .popup-upload-zone {
                border: 2px dashed #d0d0d0; border-radius: 8px; padding: 18px;
                text-align: center; cursor: pointer; transition: all 0.4s ease; background: #fafafa; margin-bottom: 14px;
            }
            .popup-upload-zone:hover {
                border-color: transparent;
                background-image: linear-gradient(#fafafa, #fafafa),
                                  linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-origin: padding-box, border-box;
                background-clip: padding-box, border-box;
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
                transform: scale(1.005);
            }
            .popup-upload-zone .icon { font-size: 1.5em; display: block; margin-bottom: 4px; transition: all 0.4s; }
            .popup-upload-zone:hover .icon { animation: rainbow-shadow 2s ease infinite; }
            .popup-upload-zone .text { font-size: 0.8em; color: #555; }
            .popup-upload-zone .sub { font-size: 0.65em; color: #bbb; }
            .popup-upload-zone input[type="file"] { display: none; }
            .popup-files { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 10px; }
            .popup-files .chip {
                background: #f0f0f0; padding: 3px 10px; border-radius: 4px; font-size: 0.7em; display: flex; align-items: center; gap: 5px;
                transition: all 0.4s;
            }
            .popup-files .chip:hover {
                background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
                color: white;
                transform: scale(1.05);
            }
            .popup-files .chip .remove { cursor: pointer; color: #bbb; transition: all 0.4s; }
            .popup-files .chip .remove:hover { color: #ff6b6b; transform: scale(1.3) rotate(90deg); }
            .popup-actions { display: flex; gap: 10px; justify-content: flex-end; }
            .popup-actions button {
                padding: 9px 24px; border: none; border-radius: 8px; font-size: 0.85em;
                font-weight: 500; cursor: pointer; font-family: 'Inter', sans-serif;
                transition: all 0.4s ease;
            }
            .popup-actions .btn-secondary { background: #f0f0f0; color: #555; }
            .popup-actions .btn-secondary:hover {
                background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
                color: white !important;
                transform: scale(1.03);
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            }
            .popup-actions .btn-primary { background: #1a1a1a; color: white; }
            .popup-actions .btn-primary:hover {
                background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
                background-size: 300% 100%;
                animation: rainbow 3s ease infinite;
                transform: scale(1.03);
                box-shadow: 0 4px 20px rgba(0,0,0,0.15);
            }
            #popupStatus { font-size: 0.7em; color: #999; margin-top: 8px; text-align: center; }
            
            .mobile-overlay {
                display: none;
                position: fixed;
                top: 0; left: 0; right: 0; bottom: 0;
                background: rgba(0,0,0,0.3);
                z-index: 999;
            }
            .mobile-overlay.show { display: block; }
            
            /* ===== SUMMARIZATION STYLES ===== */
            .summary-container {
                background: #f8f9fa;
                border-radius: 12px;
                padding: 20px;
                margin: 10px 0;
                border-left: 4px solid #667eea;
                animation: fadeInUp 0.5s ease;
            }
            .summary-container h3 {
                color: #667eea;
                margin-bottom: 10px;
            }
            .summary-container .summary-text {
                font-size: 0.9em;
                line-height: 1.6;
                color: #333;
            }
            .summary-container .summary-stats {
                display: flex;
                gap: 20px;
                margin-top: 10px;
                flex-wrap: wrap;
            }
            .summary-container .summary-stats .stat {
                background: white;
                padding: 8px 16px;
                border-radius: 8px;
                border: 1px solid #e5e5e5;
                font-size: 0.8em;
            }
            .summary-container .summary-stats .stat .num {
                font-weight: 700;
                color: #667eea;
            }
            .summary-container .topics {
                display: flex;
                flex-wrap: wrap;
                gap: 6px;
                margin-top: 10px;
            }
            .summary-container .topics .topic-tag {
                background: #667eea;
                color: white;
                padding: 2px 12px;
                border-radius: 12px;
                font-size: 0.7em;
            }
            .summary-btn {
                padding: 8px 20px;
                background: #667eea;
                color: white;
                border: none;
                border-radius: 8px;
                cursor: pointer;
                font-family: 'Inter', sans-serif;
                transition: all 0.3s;
            }
            .summary-btn:hover {
                background: #764ba2;
                transform: scale(1.02);
            }
            
            @media (max-width: 1024px) { .tools-panel { display: none; } }
            @media (max-width: 768px) {
                .sidebar {
                    position: fixed; left: 0; top: 0; width: 280px; height: 100vh;
                    z-index: 1000; transform: translateX(-100%); transition: transform 0.3s ease;
                    box-shadow: 2px 0 20px rgba(0,0,0,0.1);
                }
                .sidebar.open { transform: translateX(0); }
                .sources-toggle { display: block !important; }
                .chat-panel { margin-left: 0; }
                .chat-messages { padding: 16px; }
                .chat-input { padding: 10px 16px; flex-wrap: wrap; }
                .chat-input input { flex: 1 1 100%; order: 1; }
                .chat-input select { order: 2; flex: 1; }
                .chat-input .send-btn { order: 3; }
                .message { max-width: 92%; }
                .insights-panel { width: 100%; max-width: 100%; }
            }
            @media (max-width: 480px) {
                .popup { padding: 24px 18px; max-width: 95%; }
                .popup-title { font-size: 1.1em; }
                .popup-actions { flex-direction: column; }
                .popup-actions button { width: 100%; }
            }
        </style>
    </head>
    <body>
        <!-- Insights Panel -->
        <div class="insights-overlay" id="insightsOverlay" onclick="closeInsights()"></div>
        <div class="insights-panel" id="insightsPanel">
            <div class="insights-header">
                <h2>📊 Insights</h2>
                <button class="insights-close" onclick="closeInsights()">✕</button>
            </div>
            <div id="insightsContent">
                <div style="text-align:center;color:#999;padding:40px 0;">Loading insights...</div>
            </div>
        </div>
        
        <!-- Popup -->
        <div class="overlay" id="welcomePopup">
            <div class="popup">
                <button class="popup-close" onclick="closePopup()">✕</button>
                <div class="popup-icon">🔐</div>
                <div class="popup-title">Welcome to Enclave</div>
                <div class="popup-sub">Upload PDFs to get started. Your chats will be saved automatically.</div>
                <div class="popup-input-group">
                    <input type="text" id="popupChatName" placeholder="Chat name (optional)" value="New Chat">
                </div>
                <div class="popup-upload-zone" id="popupDropZone">
                    <span class="icon">📄</span>
                    <div class="text">Drop PDFs here or click to browse</div>
                    <div class="sub">Multiple files supported</div>
                    <input type="file" id="popupFileInput" multiple accept=".pdf">
                    <div class="popup-files" id="popupFiles"></div>
                </div>
                <div class="popup-actions">
                    <button class="btn-secondary" onclick="closePopup()">Cancel</button>
                    <button class="btn-primary" id="popupStartBtn" onclick="startChat()">Start Chat</button>
                </div>
                <div id="popupStatus"></div>
            </div>
        </div>
        
        <div class="app-container">
            <!-- Sidebar -->
            <div class="sidebar" id="sidebar">
                <div class="sidebar-header">
                    <div class="logo">🔐 enclave <span>α</span></div>
                    <div class="subtitle">Secure Knowledge Swarm</div>
                </div>
                <div class="sidebar-actions">
                    <button class="add-source-btn" onclick="showPopup()">+ Add sources</button>
                </div>
                <div class="chat-list" id="chatList">
                    <div style="text-align:center;color:#bbb;font-size:0.8em;padding:30px 0;">No sources yet</div>
                </div>
            </div>
            
            <!-- Chat Panel -->
            <div class="chat-panel">
                <div class="chat-header">
                    <div>
                        <button class="sources-toggle" onclick="toggleSources()">☰</button>
                        <span class="title" id="chatTitle">New Chat</span>
                    </div>
                    <div class="actions">
                        <button onclick="toggleUpload()">📎 Upload</button>
                        <button onclick="toggleTools()">⚙️ Tools</button>
                    </div>
                </div>
                
                <div class="upload-area" id="uploadArea">
                    <div class="drop-zone" id="dropZone">
                        <div class="text">Drop PDFs here or click to browse</div>
                        <div class="sub">Multiple files supported</div>
                        <input type="file" id="fileInput" multiple accept=".pdf">
                        <div class="uploaded-files" id="uploadedFiles"></div>
                        <button class="upload-btn" onclick="uploadFiles()">Process documents</button>
                        <div id="uploadStatus"></div>
                    </div>
                </div>
                
                <div class="chat-messages" id="chatMessages">
                    <div class="empty-state">
                        <div class="icon">🔐</div>
                        <div class="title">No chat selected</div>
                        <div class="sub">Start a new chat from the sidebar</div>
                    </div>
                </div>
                
                <div class="chat-input">
                    <input type="text" id="questionInput" placeholder="Ask a question..." onkeypress="if(event.key==='Enter') sendMessage()">
                    <select id="languageSelect">
                        <option value="en">EN</option>
                        <option value="es">ES</option>
                        <option value="fr">FR</option>
                        <option value="de">DE</option>
                        <option value="hi">HI</option>
                        <option value="zh">ZH</option>
                        <option value="ja">JA</option>
                    </select>
                    <button class="send-btn" id="sendBtn" onclick="sendMessage()">
                        <span class="btn-text">Ask ✦</span>
                    </button>
                </div>
            </div>
            
            <!-- Tools Panel (Right) -->
            <div class="tools-panel" id="toolsPanel">
                <div class="tools-section">
                    <div class="section-title">📤 Export</div>
                    <div class="tool-card" onclick="exportChat('pdf')">
                        <div class="tool-icon">📄</div>
                        <div class="tool-name">Export as PDF</div>
                        <div class="tool-desc">Download chat as PDF</div>
                    </div>
                    <div class="tool-card" onclick="exportChat('markdown')">
                        <div class="tool-icon">📝</div>
                        <div class="tool-name">Export as Markdown</div>
                        <div class="tool-desc">Download as Markdown</div>
                    </div>
                    <div class="tool-card" onclick="exportChat('text')">
                        <div class="tool-icon">📋</div>
                        <div class="tool-name">Export as Text</div>
                        <div class="tool-desc">Download as plain text</div>
                    </div>
                </div>
                
                <div class="tools-section">
                    <div class="section-title">📊 Insights</div>
                    <div class="tool-card" onclick="toggleInsights()">
                        <div class="tool-icon">📈</div>
                        <div class="tool-name">View Insights</div>
                        <div class="tool-desc">Chat analytics &amp; stats</div>
                    </div>
                </div>
                
                <div class="tools-section">
                    <div class="section-title">🤖 AI Summary</div>
                    <div class="tool-card" onclick="generateSummary()">
                        <div class="tool-icon">📝</div>
                        <div class="tool-name">Generate Summary</div>
                        <div class="tool-desc">AI-powered chat summary</div>
                    </div>
                </div>
                
                <div class="tools-section">
                    <div class="section-title">ℹ️ Help</div>
                    <div class="tool-card" onclick="alert('📖 Documentation\\n\\nAgents: Search, Synthesize, Validator\\nTech: FastAPI, PyPDF2, Docker\\nSecurity: 100% offline')">
                        <div class="tool-icon">📖</div>
                        <div class="tool-name">Documentation</div>
                        <div class="tool-desc">View project docs</div>
                    </div>
                    <div class="tool-card" onclick="alert('💡 Quick Guide\\n\\n1. Upload PDFs via popup\\n2. Ask questions\\n3. Get answers with confidence\\n4. Chats saved automatically')">
                        <div class="tool-icon">💡</div>
                        <div class="tool-name">Quick Guide</div>
                        <div class="tool-desc">How to use</div>
                    </div>
                </div>
                
                <div class="tools-footer">
                    🔒 100% Offline<br>Zero Data Leaves
                </div>
            </div>
        </div>

        <script>
            let currentSessionId = null;
            let uploadedFiles = [];
            let popupFiles = [];
            let isProcessing = false;
            let toolsVisible = true;

            function toggleSources() {
                document.getElementById('sidebar').classList.toggle('open');
                document.getElementById('mobileOverlay').classList.toggle('show');
            }
            function closeSources() {
                document.getElementById('sidebar').classList.remove('open');
                document.getElementById('mobileOverlay').classList.remove('show');
            }
            function toggleUpload() {
                document.getElementById('uploadArea').classList.toggle('visible');
            }
            function toggleTools() {
                const panel = document.getElementById('toolsPanel');
                toolsVisible = !toolsVisible;
                panel.style.display = toolsVisible ? 'flex' : 'none';
            }
            
            function toggleInsights() {
                const panel = document.getElementById('insightsPanel');
                const overlay = document.getElementById('insightsOverlay');
                panel.classList.toggle('show');
                overlay.classList.toggle('show');
                if (panel.classList.contains('show')) {
                    loadInsights();
                }
            }
            function closeInsights() {
                document.getElementById('insightsPanel').classList.remove('show');
                document.getElementById('insightsOverlay').classList.remove('show');
            }

            function showPopup() {
                document.getElementById('welcomePopup').classList.add('show');
                document.getElementById('popupChatName').value = 'New Chat';
                popupFiles = [];
                renderPopupFiles();
                document.getElementById('popupStatus').textContent = '';
                document.getElementById('popupStartBtn').disabled = false;
                document.getElementById('popupStartBtn').textContent = 'Start Chat';
            }
            function closePopup() {
                document.getElementById('welcomePopup').classList.remove('show');
            }

            const popupDropZone = document.getElementById('popupDropZone');
            const popupFileInput = document.getElementById('popupFileInput');
            popupDropZone.addEventListener('click', () => popupFileInput.click());
            popupDropZone.addEventListener('dragover', e => { e.preventDefault(); popupDropZone.style.borderColor = '#1a1a1a'; });
            popupDropZone.addEventListener('dragleave', () => { popupDropZone.style.borderColor = '#d0d0d0'; });
            popupDropZone.addEventListener('drop', e => {
                e.preventDefault();
                popupDropZone.style.borderColor = '#d0d0d0';
                const files = Array.from(e.dataTransfer.files).filter(f => f.type === 'application/pdf');
                if (files.length > 0) {
                    popupFiles = [...popupFiles, ...files];
                    renderPopupFiles();
                }
            });
            popupFileInput.addEventListener('change', e => {
                const files = Array.from(e.target.files);
                if (files.length > 0) {
                    popupFiles = [...popupFiles, ...files];
                    renderPopupFiles();
                }
                e.target.value = '';
            });

            function renderPopupFiles() {
                const container = document.getElementById('popupFiles');
                if (popupFiles.length === 0) { container.innerHTML = ''; return; }
                container.innerHTML = popupFiles.map((f, i) => `
                    <span class="chip">${f.name} (${(f.size/1024/1024).toFixed(1)}MB)
                    <span class="remove" onclick="popupFiles.splice(${i},1);renderPopupFiles();">✕</span></span>
                `).join('');
            }

            async function startChat() {
                if (popupFiles.length === 0) {
                    document.getElementById('popupStatus').textContent = '⚠ Please upload at least one PDF';
                    return;
                }
                const name = document.getElementById('popupChatName').value.trim() || 'New Chat';
                const btn = document.getElementById('popupStartBtn');
                btn.disabled = true;
                btn.textContent = 'Processing...';
                document.getElementById('popupStatus').textContent = '📤 Uploading...';
                
                try {
                    const formData = new FormData();
                    popupFiles.forEach(f => formData.append('files', f));
                    
                    const uploadRes = await fetch('/upload-multiple', { method: 'POST', body: formData });
                    const uploadData = await uploadRes.json();
                    
                    if (uploadData.status === 'success') {
                        document.getElementById('popupStatus').textContent = '✅ ' + uploadData.message;
                        closePopup();
                        currentSessionId = uploadData.session_id;
                        await loadSession(currentSessionId);
                        loadSessions();
                        setTimeout(() => {
                            addMessage('assistant', '✅ ' + uploadData.files_processed + ' documents processed. Ask your questions.');
                        }, 300);
                    } else {
                        document.getElementById('popupStatus').textContent = '⚠ ' + (uploadData.message || 'Upload failed');
                        btn.disabled = false;
                        btn.textContent = 'Start Chat';
                    }
                } catch (err) {
                    document.getElementById('popupStatus').textContent = '⚠ ' + err.message;
                    btn.disabled = false;
                    btn.textContent = 'Start Chat';
                }
            }

            function loadSessions() {
                fetch('/sessions').then(r => r.json()).then(data => {
                    const list = document.getElementById('chatList');
                    if (!data.sessions || data.sessions.length === 0) {
                        list.innerHTML = '<div style="text-align:center;color:#bbb;font-size:0.8em;padding:30px 0;">No sources yet</div>';
                        return;
                    }
                    list.innerHTML = data.sessions.map(s => {
                        const docCount = s.document_count || 0;
                        const msgCount = s.messages ? s.messages.length : 0;
                        const docs = s.documents || [];
                        return `
                            <div class="chat-item ${s.id === currentSessionId ? 'active' : ''}" onclick="loadSession('${s.id}')">
                                <span class="name">📄 ${s.name}</span>
                                <button class="delete-btn" onclick="event.stopPropagation(); deleteSession('${s.id}')">✕</button>
                                <div class="meta">
                                    <span class="badge">💬 ${msgCount} msgs</span>
                                    ${docCount > 0 ? `<span class="doc-badge">📚 ${docCount} docs</span>` : ''}
                                </div>
                                ${docCount > 0 ? `<div class="doc-list">${docs.map(d => `<span class="doc-name">${d}</span>`).join('')}</div>` : ''}
                            </div>
                        `;
                    }).join('');
                }).catch(() => {});
            }

            async function loadSession(sessionId) {
                currentSessionId = sessionId;
                try {
                    const res = await fetch('/session/' + sessionId);
                    const data = await res.json();
                    if (!data.error) {
                        document.getElementById('chatTitle').textContent = data.name || 'Chat';
                        renderMessages(data.messages || []);
                        loadSessions();
                        closeSources();
                    }
                } catch (e) { console.error('Error loading session:', e); }
            }

            function deleteSession(sessionId) {
                if (!confirm('Delete this chat?')) return;
                fetch('/session/' + sessionId, { method: 'DELETE' }).then(() => {
                    if (sessionId === currentSessionId) {
                        document.getElementById('chatMessages').innerHTML = `
                            <div class="empty-state"><div class="icon">🔐</div>
                            <div class="title">Chat deleted</div>
                            <div class="sub">Start a new conversation</div></div>`;
                        currentSessionId = null;
                        document.getElementById('chatTitle').textContent = 'New Chat';
                    }
                    loadSessions();
                });
            }

            function renderMessages(messages) {
                const area = document.getElementById('chatMessages');
                if (!messages || messages.length === 0) {
                    area.innerHTML = `<div class="empty-state"><div class="icon">🔐</div>
                        <div class="title">No messages yet</div>
                        <div class="sub">Ask a question to get started</div></div>`;
                    return;
                }
                area.innerHTML = messages.map(m => {
                    let confHtml = '';
                    if (m.metadata && m.metadata.confidence) {
                        const c = m.metadata.confidence;
                        const color = c > 70 ? '#2b8a3e' : c > 50 ? '#e67700' : '#e03131';
                        confHtml = `
                            <div class="confidence">
                                ${c}% confidence
                                <div class="confidence-bar"><div class="fill" style="width:${c}%;background:${color}"></div></div>
                            </div>`;
                    }
                    let sourcesHtml = '';
                    if (m.metadata && m.metadata.sources) {
                        sourcesHtml = `<div class="sources">📚 ${m.metadata.sources} sources from ${m.metadata.documents || 0} documents</div>`;
                    }
                    let docsHtml = '';
                    if (m.metadata && m.metadata.document_names && m.metadata.document_names.length > 0) {
                        docsHtml = `<div class="docs">📄 Documents: ${m.metadata.document_names.join(', ')}</div>`;
                    }
                    return `
                        <div class="message ${m.role}">
                            ${m.content}
                            ${confHtml}
                            ${sourcesHtml}
                            ${docsHtml}
                            <span class="time">${new Date(m.timestamp).toLocaleTimeString()}</span>
                        </div>
                    `;
                }).join('');
                area.scrollTop = area.scrollHeight;
            }

            function addMessage(role, content, metadata = {}) {
                const area = document.getElementById('chatMessages');
                const empty = area.querySelector('.empty-state');
                if (empty) empty.remove();
                
                const div = document.createElement('div');
                div.className = 'message ' + role;
                div.innerHTML = content;
                
                if (metadata.confidence) {
                    const c = metadata.confidence;
                    const color = c > 70 ? '#2b8a3e' : c > 50 ? '#e67700' : '#e03131';
                    div.innerHTML += `
                        <div class="confidence">
                            ${c}% confidence
                            <div class="confidence-bar"><div class="fill" style="width:${c}%;background:${color}"></div></div>
                        </div>`;
                }
                if (metadata.sources) {
                    div.innerHTML += `<div class="sources">📚 ${metadata.sources} sources from ${metadata.documents || 0} documents</div>`;
                }
                if (metadata.document_names && metadata.document_names.length > 0) {
                    div.innerHTML += `<div class="docs">📄 Documents: ${metadata.document_names.join(', ')}</div>`;
                }
                div.innerHTML += `<span class="time">${new Date().toLocaleTimeString()}</span>`;
                area.appendChild(div);
                area.scrollTop = area.scrollHeight;
            }

            function sendMessage() {
                const input = document.getElementById('questionInput');
                const question = input.value.trim();
                if (!question || isProcessing) return;
                if (!currentSessionId) { showPopup(); return; }
                
                const language = document.getElementById('languageSelect').value;
                input.value = '';
                isProcessing = true;
                document.getElementById('sendBtn').disabled = true;
                addMessage('user', question);
                
                const typingDiv = document.createElement('div');
                typingDiv.className = 'message assistant';
                typingDiv.id = 'typingIndicator';
                typingDiv.innerHTML = `<div class="typing-indicator"><span></span><span></span><span></span></div>`;
                document.getElementById('chatMessages').appendChild(typingDiv);
                document.getElementById('chatMessages').scrollTop = document.getElementById('chatMessages').scrollHeight;
                
                fetch('/ask', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ question, language, session_id: currentSessionId })
                })
                .then(r => r.json())
                .then(data => {
                    document.getElementById('typingIndicator')?.remove();
                    if (data.error) {
                        addMessage('assistant', '⚠ ' + data.error);
                    } else {
                        addMessage('assistant', data.final_answer, {
                            confidence: data.confidence?.percentage || 0,
                            sources: data.sources_found || 0,
                            documents: data.documents_found || 0,
                            document_names: data.document_names || []
                        });
                    }
                    loadSessions();
                })
                .catch(err => {
                    document.getElementById('typingIndicator')?.remove();
                    addMessage('assistant', '⚠ ' + err.message);
                })
                .finally(() => {
                    isProcessing = false;
                    document.getElementById('sendBtn').disabled = false;
                    input.focus();
                });
            }

            const dropZone = document.getElementById('dropZone');
            const fileInput = document.getElementById('fileInput');
            dropZone.addEventListener('click', () => fileInput.click());
            dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.style.borderColor = '#1a1a1a'; });
            dropZone.addEventListener('dragleave', () => { dropZone.style.borderColor = '#d0d0d0'; });
            dropZone.addEventListener('drop', e => {
                e.preventDefault();
                dropZone.style.borderColor = '#d0d0d0';
                const files = Array.from(e.dataTransfer.files).filter(f => f.type === 'application/pdf');
                if (files.length > 0) {
                    uploadedFiles = [...uploadedFiles, ...files];
                    renderUploadedFiles();
                }
            });
            fileInput.addEventListener('change', e => {
                const files = Array.from(e.target.files);
                if (files.length > 0) {
                    uploadedFiles = [...uploadedFiles, ...files];
                    renderUploadedFiles();
                }
                e.target.value = '';
            });

            function renderUploadedFiles() {
                const container = document.getElementById('uploadedFiles');
                container.innerHTML = uploadedFiles.map((f, i) => `
                    <span class="file-chip">${f.name} (${(f.size/1024/1024).toFixed(1)}MB)
                    <span class="remove" onclick="uploadedFiles.splice(${i},1);renderUploadedFiles();">✕</span></span>
                `).join('');
            }

            function uploadFiles() {
                if (uploadedFiles.length === 0) { alert('Select a PDF file first'); return; }
                const btn = event.target;
                btn.disabled = true;
                btn.textContent = 'Processing...';
                document.getElementById('uploadStatus').textContent = 'Uploading...';
                const formData = new FormData();
                uploadedFiles.forEach(f => formData.append('files', f));
                fetch('/upload-multiple', { method: 'POST', body: formData })
                .then(r => r.json())
                .then(data => {
                    document.getElementById('uploadStatus').textContent = '✓ ' + data.message;
                    uploadedFiles = [];
                    renderUploadedFiles();
                    if (data.session_id) {
                        currentSessionId = data.session_id;
                        loadSession(currentSessionId);
                        loadSessions();
                        addMessage('assistant', '✓ ' + data.files_processed + ' documents processed.');
                    }
                })
                .catch(err => {
                    document.getElementById('uploadStatus').textContent = '⚠ ' + err.message;
                })
                .finally(() => {
                    btn.disabled = false;
                    btn.textContent = 'Process documents';
                });
            }

            // ===== EXPORT =====
            async function exportChat(format) {
                if (!currentSessionId) {
                    alert('No chat selected to export');
                    return;
                }
                try {
                    const res = await fetch('/export', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ session_id: currentSessionId, format: format })
                    });
                    const blob = await res.blob();
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    const extensions = { pdf: 'pdf', markdown: 'md', text: 'txt' };
                    a.download = `chat.${extensions[format] || 'txt'}`;
                    document.body.appendChild(a);
                    a.click();
                    a.remove();
                    window.URL.revokeObjectURL(url);
                } catch (err) {
                    alert('Error exporting: ' + err.message);
                }
            }

            // ===== INSIGHTS =====
            async function loadInsights() {
                if (!currentSessionId) {
                    document.getElementById('insightsContent').innerHTML = `
                        <div style="text-align:center;color:#999;padding:40px 0;">
                            <div style="font-size:2em;margin-bottom:10px;">📊</div>
                            <p>No chat selected</p>
                            <p style="font-size:0.8em;">Select a chat to view insights</p>
                        </div>`;
                    return;
                }
                try {
                    const res = await fetch('/insights/' + currentSessionId);
                    const data = await res.json();
                    
                    if (data.error) {
                        document.getElementById('insightsContent').innerHTML = `
                            <div style="text-align:center;color:#999;padding:40px 0;">
                                <div style="font-size:2em;margin-bottom:10px;">📊</div>
                                <p>${data.error}</p>
                            </div>`;
                        return;
                    }
                    
                    let topicsHtml = '';
                    const colors = ['#ff6b6b', '#ffd93d', '#6bcb77', '#4d96ff', '#9b59b6', '#ff9f43'];
                    let colorIndex = 0;
                    const sortedTopics = Object.entries(data.topics || {}).sort((a, b) => b[1] - a[1]);
                    const maxTopic = sortedTopics.length > 0 ? sortedTopics[0][1] : 1;
                    for (const [topic, count] of sortedTopics) {
                        if (count > 0) {
                            const pct = (count / maxTopic) * 100;
                            topicsHtml += `
                                <div style="margin-bottom:8px;">
                                    <div style="display:flex;justify-content:space-between;font-size:0.8em;">
                                        <span>${topic}</span>
                                        <span>${count}</span>
                                    </div>
                                    <div class="topic-bar">
                                        <div class="fill" style="width:${pct}%;background:${colors[colorIndex % colors.length]}"></div>
                                    </div>
                                </div>`;
                            colorIndex++;
                        }
                    }
                    
                    let activityHtml = '';
                    const activityData = data.activity || {};
                    const maxActivity = Math.max(...Object.values(activityData), 1);
                    const days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
                    for (const day of days) {
                        const count = activityData[day] || 0;
                        let cls = 'low';
                        if (count > maxActivity * 0.6) cls = 'high';
                        else if (count > maxActivity * 0.3) cls = 'medium';
                        activityHtml += `
                            <div class="activity-day ${cls}">
                                <div class="day">${day}</div>
                                <div class="count">${count}</div>
                            </div>`;
                    }
                    
                    let qTypesHtml = '';
                    const qColors = ['#4d96ff', '#6bcb77', '#ffd93d', '#e5e5e5'];
                    let qIndex = 0;
                    const questionTypes = data.question_types || {};
                    const totalQ = Object.values(questionTypes).reduce((a, b) => a + b, 0) || 1;
                    for (const [type, count] of Object.entries(questionTypes)) {
                        if (count > 0) {
                            const pct = (count / totalQ) * 100;
                            qTypesHtml += `
                                <div style="display:flex;justify-content:space-between;font-size:0.8em;padding:2px 0;">
                                    <span>${type}</span>
                                    <span>${count} (${Math.round(pct)}%)</span>
                                </div>
                                <div class="topic-bar">
                                    <div class="fill" style="width:${pct}%;background:${qColors[qIndex % qColors.length]}"></div>
                                </div>`;
                            qIndex++;
                        }
                    }
                    
                    const topQuestions = data.top_questions || [];
                    
                    document.getElementById('insightsContent').innerHTML = `
                        <div class="insight-item">
                            <div class="label">📊 Total Questions</div>
                            <div class="value">${data.total_questions || 0}</div>
                        </div>
                        <div class="insight-item">
                            <div class="label">💬 Total Messages</div>
                            <div class="value">${data.total_messages || 0}</div>
                        </div>
                        <div class="insight-item">
                            <div class="label">📚 Documents</div>
                            <div class="value">${data.document_count || 0}</div>
                        </div>
                        <div class="insight-item">
                            <div class="label">📈 Top Topics</div>
                            ${topicsHtml || '<div style="font-size:0.8em;color:#999;">No topics yet</div>'}
                        </div>
                        <div class="insight-item">
                            <div class="label">❓ Question Types</div>
                            ${qTypesHtml || '<div style="font-size:0.8em;color:#999;">No questions yet</div>'}
                        </div>
                        <div class="insight-item">
                            <div class="label">📅 Activity</div>
                            <div class="activity-grid">${activityHtml}</div>
                        </div>
                        ${topQuestions.length > 0 ? `
                            <div class="insight-item">
                                <div class="label">🔄 Recent Questions</div>
                                ${topQuestions.map(q => `<div style="font-size:0.8em;padding:4px 0;border-bottom:1px solid #f5f5f5;">${q}</div>`).join('')}
                            </div>
                        ` : ''}
                    `;
                } catch (err) {
                    document.getElementById('insightsContent').innerHTML = `
                        <div style="text-align:center;color:#999;padding:40px 0;">
                            <div style="font-size:2em;margin-bottom:10px;">📊</div>
                            <p>Error loading insights: ${err.message}</p>
                        </div>`;
                }
            }

            // ===== AI SUMMARIZATION =====
            async function generateSummary() {
                if (!currentSessionId) {
                    alert('Please select a chat first');
                    return;
                }
                
                // Show loading indicator
                const loadingDiv = document.createElement('div');
                loadingDiv.id = 'summaryLoading';
                loadingDiv.style.cssText = 'text-align:center;padding:20px;color:#667eea;font-weight:500;';
                loadingDiv.innerHTML = `
                    <div style="display:flex;align-items:center;justify-content:center;gap:10px;">
                        <div style="width:20px;height:20px;border:3px solid #f3f3f3;border-top:3px solid #667eea;border-radius:50%;animation:spin 1s linear infinite;"></div>
                        <span>Generating AI summary...</span>
                    </div>
                    <style>
                        @keyframes spin {
                            0% { transform: rotate(0deg); }
                            100% { transform: rotate(360deg); }
                        }
                    </style>
                `;
                
                // Insert after last message
                const chatArea = document.getElementById('chatMessages');
                chatArea.appendChild(loadingDiv);
                chatArea.scrollTop = chatArea.scrollHeight;
                
                try {
                    const response = await fetch('/summarize', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ session_id: currentSessionId })
                    });
                    
                    const data = await response.json();
                    
                    // Remove loading indicator
                    document.getElementById('summaryLoading')?.remove();
                    
                    if (data.error) {
                        addMessage('assistant', '⚠️ ' + data.error);
                        return;
                    }
                    
                    // Build summary HTML
                    let summaryHTML = `
                        <div class="summary-container">
                            <h3>📝 AI Chat Summary</h3>
                            <div class="summary-text">${data.summary}</div>
                            
                            <div class="summary-stats">
                                <div class="stat">
                                    📊 Total Messages: <span class="num">${data.stats.total_messages}</span>
                                </div>
                                <div class="stat">
                                    ❓ Questions: <span class="num">${data.stats.questions}</span>
                                </div>
                                <div class="stat">
                                    ✅ Answers: <span class="num">${data.stats.answers}</span>
                                </div>
                            </div>
                            
                            ${data.key_topics && data.key_topics.length > 0 ? `
                                <div class="topics">
                                    ${data.key_topics.map(t => `<span class="topic-tag">${t}</span>`).join('')}
                                </div>
                            ` : ''}
                            
                            <div style="margin-top:10px;font-size:0.7em;color:#999;">
                                🤖 Model: ${data.model_used || 'distilbart-cnn-12-6'} 
                                ${!data.model_loaded ? ' (Fallback mode)' : ''}
                            </div>
                        </div>
                    `;
                    
                    // Add summary as a message
                    addMessage('assistant', summaryHTML);
                    
                } catch (err) {
                    document.getElementById('summaryLoading')?.remove();
                    addMessage('assistant', '⚠️ Error generating summary: ' + err.message);
                }
            }

            setTimeout(() => { showPopup(); }, 500);
            loadSessions();
            window.addEventListener('resize', () => { if (window.innerWidth > 768) closeSources(); });
        </script>
    </body>
    </html>
    """

@app.get("/sessions")
async def get_sessions():
    sessions_list = []
    for sid, session in all_sessions.items():
        sessions_list.append({
            "id": sid,
            "name": session.get("name", "Chat"),
            "created_at": session.get("created_at", datetime.now().isoformat()),
            "messages": session.get("messages", []),
            "documents": list(session.get("documents", {}).keys()),
            "document_count": len(session.get("documents", {}))
        })
    return {"sessions": sessions_list}

@app.post("/session/new")
async def new_session():
    session_id = create_session(f"Chat {len(all_sessions)+1}")
    return {"session_id": session_id}

@app.get("/session/{session_id}")
async def get_session(session_id: str):
    session = all_sessions.get(session_id)
    if not session:
        return {"error": "Session not found"}
    return session

@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    if session_id in all_sessions:
        del all_sessions[session_id]
    return {"status": "deleted"}

@app.get("/insights/{session_id}")
async def get_insights(session_id: str):
    return get_chat_insights(session_id)

@app.post("/export")
async def export_chat(export_req: ExportRequest):
    session = all_sessions.get(export_req.session_id)
    if not session:
        return {"error": "Session not found"}
    
    messages = session.get("messages", [])
    chat_name = session.get("name", "Chat")
    
    if export_req.format == "pdf":
        return await export_pdf(chat_name, messages)
    elif export_req.format == "markdown":
        return await export_markdown(chat_name, messages)
    elif export_req.format == "text":
        return await export_text(chat_name, messages)
    else:
        return {"error": "Invalid format"}

@app.post("/ask")
async def ask_question(question: Question):
    session_id = question.session_id
    
    if not session_id or session_id not in all_sessions:
        session_id = create_session("New Chat")
    
    session = all_sessions[session_id]
    
    if not session["chunks"]:
        return {"error": "No documents uploaded for this chat. Please upload a PDF first."}
    
    search_results, _ = search_documents(session_id, question.question)
    
    if search_results:
        answer = synthesize_answer(question.question, search_results)
    else:
        answer = "I couldn't find relevant information to answer your question."
    
    confidence = 0
    if search_results:
        doc_count = len(set(r["filename"] for r in search_results))
        confidence = min(90, 30 + (len(search_results) * 5) + (doc_count * 10))
    
    metadata = {
        "confidence": confidence,
        "sources": len(search_results),
        "documents": len(set(r["filename"] for r in search_results)) if search_results else 0,
        "document_names": list(set(r["filename"] for r in search_results)) if search_results else []
    }
    
    session["messages"].append({"role": "user", "content": question.question, "timestamp": datetime.now().isoformat()})
    session["messages"].append({
        "role": "assistant", 
        "content": answer, 
        "timestamp": datetime.now().isoformat(),
        "metadata": metadata
    })
    
    return {
        "final_answer": answer,
        "confidence": {"percentage": confidence, "label": "High" if confidence > 70 else "Medium" if confidence > 40 else "Low"},
        "sources_found": len(search_results),
        "documents_found": len(set(r["filename"] for r in search_results)) if search_results else 0,
        "document_names": list(set(r["filename"] for r in search_results)) if search_results else [],
        "session_id": session_id
    }

@app.post("/upload-multiple")
async def upload_multiple_files(files: List[UploadFile] = File(...)):
    session_id = create_session(f"Chat {len(all_sessions)+1}")
    session = all_sessions[session_id]
    
    processed = 0
    filenames = []
    
    for file in files:
        if file.filename.endswith('.pdf'):
            try:
                file_path = f"/app/data/{file.filename}"
                with open(file_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)
                
                text = ""
                with open(file_path, 'rb') as f:
                    pdf = PyPDF2.PdfReader(f)
                    for page_num, page in enumerate(pdf.pages):
                        text += f"\n[PAGE {page_num + 1}]\n{page.extract_text()}\n"
                
                session["documents"][file.filename] = text
                
                words = text.split()
                chunk_size = 400
                for i in range(0, len(words), chunk_size):
                    chunk = ' '.join(words[i:i+chunk_size])
                    if chunk.strip():
                        session["chunks"].append({
                            "text": chunk,
                            "filename": file.filename
                        })
                
                processed += 1
                filenames.append(file.filename)
                logger.info(f"Processed: {file.filename}")
            except Exception as e:
                logger.error(f"Error processing {file.filename}: {str(e)}")
    
    if processed > 0:
        return {
            "status": "success",
            "message": f"Processed {processed} documents successfully",
            "files_processed": processed,
            "filenames": filenames,
            "session_id": session_id,
            "chunks_created": len(session["chunks"])
        }
    else:
        return {"status": "error", "message": "No valid PDF files found"}

@app.get("/status")
async def get_status():
    total_docs = 0
    for sid, session in all_sessions.items():
        total_docs += len(session.get("documents", {}))
    
    return {
        "project": "Enclave",
        "version": "2.1.0",
        "status": "ready",
        "sessions": len(all_sessions),
        "security": "100% offline",
        "total_documents": total_docs,
        "summarization": "active" if summarization_agent.is_model_loaded() else "fallback"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
