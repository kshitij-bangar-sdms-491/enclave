"""
ENCLAVE - COMPLETE WORKING VERSION
All features working: Insights, Animations, Summary, Multi-PDF, Voice
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response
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
import requests
from collections import Counter, defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Enclave")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

all_sessions = {}

# ========== OLLAMA ==========
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:3b"

def call_ollama(prompt):
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "temperature": 0.3,
                "max_tokens": 300
            },
            timeout=30
        )
        if response.status_code == 200:
            return response.json().get("response", "").strip()
        return None
    except Exception as e:
        logger.error(f"Ollama error: {e}")
        return None

# ========== CLASSES ==========

class Question(BaseModel):
    question: str
    top_k: int = 5
    language: str = "en"
    session_id: Optional[str] = None

class ExportRequest(BaseModel):
    session_id: str
    format: str

class SummarizeRequest(BaseModel):
    session_id: str
    length: Optional[str] = "medium"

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

create_session("Default Chat")

# ========== SEARCH ==========

def search_documents(session_id, query, top_k=5):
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
    return scored[:top_k], f"Found {len(scored)} matches"

# ========== ANSWER GENERATION ==========

def generate_answer(question, search_results):
    if not search_results:
        return "I couldn't find relevant information in the documents."
    
    context = ""
    doc_count = len(set(r["filename"] for r in search_results))
    
    for r in search_results[:5]:
        filename = r["filename"]
        text = r["text"].replace("[PAGE", "").replace("]", "").strip()
        if len(text) > 500:
            text = text[:500] + "..."
        context += f"📄 From {filename}:\n{text}\n\n"
    
    prompt = f"""Answer based on the context below. There are {doc_count} documents provided.

CONTEXT:
{context}

QUESTION: {question}

If the answer is not in the context, say "I couldn't find this information in the documents."

ANSWER:"""
    
    answer = call_ollama(prompt)
    if answer:
        return answer
    
    # Fallback
    parts = []
    for r in search_results[:3]:
        text = r["text"].replace("[PAGE", "").replace("]", "").strip()
        if len(text) > 300:
            text = text[:300] + "..."
        parts.append(f"📄 From {r['filename']}: {text}")
    return "\n\n".join(parts) if parts else "No answer available."

def score_confidence(search_results):
    if not search_results:
        return {"percentage": 0, "label": "No sources"}
    doc_count = len(set(r["filename"] for r in search_results))
    source_count = len(search_results)
    score = min(90, 30 + (source_count * 10) + (doc_count * 15))
    label = "High" if score > 70 else "Medium" if score > 40 else "Low"
    return {"percentage": score, "label": label}

# ========== SUMMARIZATION ==========

def summarize_chat(messages):
    if not messages:
        return "No messages to summarize."
    
    conversation = ""
    for m in messages[-15:]:
        role = "User" if m["role"] == "user" else "Assistant"
        conversation += f"{role}: {m['content']}\n"
    
    prompt = f"""Summarize this conversation concisely:

CONVERSATION:
{conversation}

SUMMARY:"""
    
    summary = call_ollama(prompt)
    if summary:
        return summary
    
    # Fallback
    questions = [m for m in messages if m["role"] == "user"]
    answers = [m for m in messages if m["role"] == "assistant"]
    
    if not questions:
        return "No questions asked in this chat."
    
    parts = []
    parts.append(f"📊 Chat Summary")
    parts.append(f"• Total Messages: {len(messages)}")
    parts.append(f"• Questions: {len(questions)}")
    parts.append(f"• Answers: {len(answers)}")
    
    if len(questions) <= 5:
        parts.append("")
        parts.append("📝 Key Questions:")
        for i, q in enumerate(questions, 1):
            q_text = q['content'][:80] + "..." if len(q['content']) > 80 else q['content']
            parts.append(f"  {i}. {q_text}")
    else:
        parts.append(f"\n📝 Topics: {', '.join([q['content'][:40] + '...' for q in questions[:3]])}")
    
    return "\n".join(parts)

# ========== INSIGHTS ==========

def get_chat_insights(session_id):
    session = all_sessions.get(session_id)
    if not session:
        return {"error": "Session not found"}
    
    messages = session.get("messages", [])
    questions = [m["content"] for m in messages if m["role"] == "user"]
    doc_names = list(session.get("documents", {}).keys())
    
    # Topic extraction
    topic_keywords = {
        "AI/ML": ["ai", "artificial", "intelligence", "machine", "learning", "neural", "deep", "model", "ml"],
        "Security": ["security", "secure", "privacy", "data", "protection", "encryption", "auth", "password"],
        "Deployment": ["deploy", "container", "docker", "kubernetes", "server", "cloud", "host", "aws"],
        "Architecture": ["architecture", "design", "system", "structure", "component", "service", "microservice"],
        "Language": ["language", "translation", "translate", "multi", "lingual", "nlp"],
        "Performance": ["speed", "fast", "performance", "efficient", "optimize", "load", "latency"],
        "Documentation": ["document", "manual", "guide", "tutorial", "help", "faq"]
    }
    
    topic_counts = {topic: 0 for topic in topic_keywords}
    all_text = " ".join(questions).lower()
    
    for topic, keywords in topic_keywords.items():
        for keyword in keywords:
            if keyword in all_text:
                topic_counts[topic] += 1
    
    # Question types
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
    
    # Activity by day
    day_counts = defaultdict(int)
    for m in messages:
        try:
            day = datetime.fromisoformat(m["timestamp"]).strftime("%a")
            day_counts[day] += 1
        except:
            pass
    
    days_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    activity = {day: day_counts.get(day, 0) for day in days_order}
    
    # Confidence over time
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

# ========== API ==========

@app.get("/", response_class=HTMLResponse)
async def home():
    try:
        with open("app_enhanced.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except:
        return HTMLResponse(content="<h1>🔐 Enclave</h1>")

@app.get("/sessions")
async def get_sessions():
    sessions = []
    for sid, session in all_sessions.items():
        sessions.append({
            "id": sid,
            "name": session.get("name", "Chat"),
            "created_at": session.get("created_at", datetime.now().isoformat()),
            "messages": session.get("messages", []),
            "documents": list(session.get("documents", {}).keys()),
            "document_count": len(session.get("documents", {}))
        })
    return {"sessions": sessions}

@app.post("/session/new")
async def new_session():
    session_id = create_session(f"Chat {len(all_sessions)+1}")
    return {"session_id": session_id}

@app.get("/session/{session_id}")
async def get_session(session_id: str):
    return all_sessions.get(session_id, {"error": "Session not found"})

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
        return JSONResponse({"error": "Session not found"}, status_code=404)
    
    messages = session.get("messages", [])
    if not messages:
        return JSONResponse({"error": "No messages to export"}, status_code=400)
    
    chat_name = session.get("name", "Chat")
    safe_name = re.sub(r'[^a-zA-Z0-9\-_]', '_', chat_name)
    
    try:
        if export_req.format == "pdf":
            from reportlab.lib.pagesizes import letter
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import inch
            from reportlab.lib.enums import TA_CENTER
            import io
            
            buffer = io.BytesIO()
            doc = SimpleDocTemplate(buffer, pagesize=letter)
            
            styles = getSampleStyleSheet()
            title_style = ParagraphStyle('CustomTitle', parent=styles['Heading1'], fontSize=16, alignment=TA_CENTER, spaceAfter=12)
            heading_style = ParagraphStyle('CustomHeading', parent=styles['Heading2'], fontSize=12, spaceAfter=6)
            normal_style = ParagraphStyle('CustomNormal', parent=styles['Normal'], fontSize=10, spaceAfter=6)
            
            story = []
            story.append(Paragraph(f"Enclave Chat: {chat_name}", title_style))
            story.append(Spacer(1, 0.25*inch))
            story.append(Paragraph(f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", normal_style))
            story.append(Spacer(1, 0.25*inch))
            
            for m in messages:
                role = "User" if m["role"] == "user" else "Assistant"
                story.append(Paragraph(f"<b>{role}:</b>", heading_style))
                content = m["content"]
                content = re.sub(r'\*\*.*?\*\*', '', content)
                for line in content.split('\n'):
                    if line.strip():
                        story.append(Paragraph(line.strip(), normal_style))
                story.append(Spacer(1, 0.1*inch))
            
            doc.build(story)
            pdf_bytes = buffer.getvalue()
            buffer.close()
            
            return Response(
                content=pdf_bytes,
                media_type="application/pdf",
                headers={"Content-Disposition": f"attachment; filename={safe_name}.pdf"}
            )
        
        elif export_req.format == "markdown":
            md_content = f"# Enclave Chat: {chat_name}\n\n"
            md_content += f"*Exported on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n\n---\n\n"
            for m in messages:
                role = "👤 User" if m["role"] == "user" else "🤖 Assistant"
                md_content += f"### {role}\n\n"
                content = m["content"]
                content = re.sub(r'\*\*.*?\*\*', '', content)
                md_content += f"{content}\n\n---\n\n"
            return Response(
                content=md_content.encode('utf-8'),
                media_type="text/markdown",
                headers={"Content-Disposition": f"attachment; filename={safe_name}.md"}
            )
        
        elif export_req.format == "text":
            txt_content = f"ENCLAVE CHAT: {chat_name}\n"
            txt_content += f"Exported on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            txt_content += "=" * 50 + "\n\n"
            for m in messages:
                role = "User" if m["role"] == "user" else "Assistant"
                content = m["content"]
                content = re.sub(r'\*\*.*?\*\*', '', content)
                txt_content += f"[{role}]\n{content}\n"
                txt_content += "-" * 30 + "\n"
            return Response(
                content=txt_content.encode('utf-8'),
                media_type="text/plain",
                headers={"Content-Disposition": f"attachment; filename={safe_name}.txt"}
            )
        
        else:
            return JSONResponse({"error": "Invalid format"}, status_code=400)
            
    except Exception as e:
        logger.error(f"Export error: {str(e)}")
        return JSONResponse({"error": f"Export failed: {str(e)}"}, status_code=500)

@app.post("/summarize")
async def summarize_chat_endpoint(summarize_req: SummarizeRequest):
    try:
        session = all_sessions.get(summarize_req.session_id)
        if not session:
            return {
                "summary": "Session not found",
                "total_messages": 0,
                "chat_name": "Unknown",
                "session_id": summarize_req.session_id
            }
        
        messages = session.get("messages", [])
        
        if not messages:
            return {
                "summary": "No messages to summarize",
                "total_messages": 0,
                "chat_name": session.get("name", "Chat"),
                "session_id": summarize_req.session_id
            }
        
        summary_text = summarize_chat(messages)
        
        return {
            "summary": summary_text,
            "total_messages": len(messages),
            "chat_name": session.get("name", "Chat"),
            "session_id": summarize_req.session_id
        }
        
    except Exception as e:
        logger.error(f"Summary error: {e}")
        return {
            "summary": f"Error: {str(e)}",
            "total_messages": 0,
            "chat_name": "Error",
            "session_id": summarize_req.session_id
        }

@app.post("/ask")
async def ask_question(question: Question):
    session_id = question.session_id
    if not session_id or session_id not in all_sessions:
        session_id = create_session("New Chat")
    
    session = all_sessions[session_id]
    if not session["chunks"]:
        return {"error": "No documents uploaded. Please upload a PDF first."}
    
    search_results, search_status = search_documents(session_id, question.question, question.top_k)
    answer = generate_answer(question.question, search_results)
    confidence = score_confidence(search_results)
    
    doc_names = list(set(r["filename"] for r in search_results)) if search_results else []
    
    session["messages"].append({"role": "user", "content": question.question, "timestamp": datetime.now().isoformat()})
    session["messages"].append({
        "role": "assistant", 
        "content": answer, 
        "timestamp": datetime.now().isoformat(),
        "metadata": {
            "confidence": confidence["percentage"],
            "sources": len(search_results),
            "documents": len(doc_names),
            "document_names": doc_names
        }
    })
    
    return {
        "final_answer": answer,
        "confidence": confidence,
        "sources_found": len(search_results),
        "documents_found": len(doc_names),
        "document_names": doc_names,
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
                for i in range(0, len(words), 400):
                    chunk = ' '.join(words[i:i+400])
                    if chunk.strip():
                        session["chunks"].append({
                            "text": chunk,
                            "filename": file.filename
                        })
                processed += 1
                filenames.append(file.filename)
                logger.info(f"Processed: {file.filename}")
            except Exception as e:
                logger.error(f"Error: {e}")
    
    if processed > 0:
        return {
            "status": "success",
            "message": f"Processed {processed} documents",
            "files_processed": processed,
            "filenames": filenames,
            "session_id": session_id,
            "chunks_created": len(session["chunks"])
        }
    return {"status": "error", "message": "No valid PDF files found"}

@app.get("/status")
async def get_status():
    ollama_status = "disconnected"
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        if r.status_code == 200:
            ollama_status = "connected"
    except:
        pass
    
    return {
        "project": "Enclave",
        "version": "3.0.0",
        "status": "ready",
        "sessions": len(all_sessions),
        "model": OLLAMA_MODEL,
        "ollama": ollama_status
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
