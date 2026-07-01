from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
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
from fpdf import FPDF

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Enclave")

# Store everything per session
all_sessions = {}  # session_id -> {name, messages, documents: {filename: text}}

class Question(BaseModel):
    question: str
    top_k: int = 3
    language: str = "en"
    session_id: Optional[str] = None

class ExportRequest(BaseModel):
    session_id: str
    format: str

def create_session(name="New Chat"):
    session_id = str(uuid.uuid4())[:8]
    all_sessions[session_id] = {
        "id": session_id,
        "name": name,
        "created_at": datetime.now().isoformat(),
        "messages": [],
        "documents": {},  # filename -> full_text
        "chunks": []      # list of {text, filename}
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
    results = scored[:top_k]
    
    if results:
        doc_count = len(set(r["filename"] for r in results))
        return results, f"Found {len(results)} matches across {doc_count} documents"
    else:
        return [], "No relevant information found"

# ========== SYNTHESIZE FUNCTION ==========
def synthesize_answer(question, search_results):
    if not search_results:
        return "I couldn't find relevant information to answer your question."
    
    # Group by document
    docs = {}
    for r in search_results:
        filename = r.get("filename", "Unknown")
        if filename not in docs:
            docs[filename] = []
        docs[filename].append(r["text"])
    
    response_parts = []
    
    # Check if user wants per-document summary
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

# ========== EXPORT FUNCTIONS ==========
async def export_pdf(chat_name, messages):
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

# ========== API ENDPOINTS ==========

@app.get("/", response_class=HTMLResponse)
async def home():
    try:
        with open("app_enhanced.html", "r") as f:
            return f.read()
    except:
        return HTMLResponse("""
        <html>
            <body>
                <h1>Enclave</h1>
                <p>Loading...</p>
            </body>
        </html>
        """)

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
    insights = get_chat_insights(session_id)
    return insights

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
    
    # If no session_id or invalid, create new
    if not session_id or session_id not in all_sessions:
        session_id = create_session("New Chat")
    
    session = all_sessions[session_id]
    
    # Check if documents exist
    if not session["chunks"]:
        return {"error": "No documents uploaded for this chat. Please upload a PDF first."}
    
    # Search
    search_results, search_status = search_documents(session_id, question.question)
    
    # Synthesize
    if search_results:
        answer = synthesize_answer(question.question, search_results)
    else:
        answer = "I couldn't find relevant information to answer your question."
    
    # Calculate confidence
    confidence = 0
    if search_results:
        doc_count = len(set(r["filename"] for r in search_results))
        confidence = min(90, 30 + (len(search_results) * 5) + (doc_count * 10))
    
    # Save messages
    session["messages"].append({"role": "user", "content": question.question, "timestamp": datetime.now().isoformat()})
    session["messages"].append({
        "role": "assistant", 
        "content": answer, 
        "timestamp": datetime.now().isoformat(),
        "metadata": {
            "confidence": confidence,
            "sources": len(search_results),
            "documents": len(set(r["filename"] for r in search_results)) if search_results else 0,
            "document_names": list(set(r["filename"] for r in search_results)) if search_results else []
        }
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
    # Create a new session for these files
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
                
                # Extract text
                text = ""
                with open(file_path, 'rb') as f:
                    pdf = PyPDF2.PdfReader(f)
                    for page_num, page in enumerate(pdf.pages):
                        text += f"\n[PAGE {page_num + 1}]\n{page.extract_text()}\n"
                
                # Store full text
                session["documents"][file.filename] = text
                
                # Create chunks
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

@app.post("/upload-to-session")
async def upload_to_session(
    files: List[UploadFile] = File(...),
    session_id: Optional[str] = None
):
    # If no session_id or invalid, create new
    if not session_id or session_id not in all_sessions:
        session_id = create_session("New Chat")
    
    session = all_sessions[session_id]
    processed = 0
    filenames = []
    
    for file in files:
        if file.filename.endswith('.pdf'):
            try:
                file_path = f"/app/data/{session_id}_{file.filename}"
                with open(file_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)
                
                # Extract text
                text = ""
                with open(file_path, 'rb') as f:
                    pdf = PyPDF2.PdfReader(f)
                    for page_num, page in enumerate(pdf.pages):
                        text += f"\n[PAGE {page_num + 1}]\n{page.extract_text()}\n"
                
                # Store full text
                session["documents"][file.filename] = text
                
                # Create chunks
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
                logger.info(f"Processed: {file.filename} for session {session_id}")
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
        "version": "2.0.0",
        "status": "ready",
        "sessions": len(all_sessions),
        "security": "100% offline",
        "total_documents": total_docs
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
