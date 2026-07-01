from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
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
import json
import sqlite3
from collections import Counter, defaultdict
from fpdf import FPDF

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Enclave")

# Add CORS for React
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:8000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ========== DATABASE SETUP ==========
DB_PATH = "/app/data/enclave.db"

def init_db():
    """Initialize SQLite database"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # Create sessions table
    c.execute('''CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        name TEXT,
        created_at TEXT
    )''')
    
    # Create messages table
    c.execute('''CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT,
        role TEXT,
        content TEXT,
        timestamp TEXT,
        metadata TEXT,
        FOREIGN KEY (session_id) REFERENCES sessions (id)
    )''')
    
    # Create documents table
    c.execute('''CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT,
        filename TEXT,
        content TEXT,
        chunks TEXT,
        FOREIGN KEY (session_id) REFERENCES sessions (id)
    )''')
    
    conn.commit()
    conn.close()
    logger.info("Database initialized")

# Initialize database on startup
init_db()

def get_db():
    """Get database connection"""
    return sqlite3.connect(DB_PATH)

# ========== DATA CLASSES ==========
class Question(BaseModel):
    question: str
    top_k: int = 3
    language: str = "en"
    session_id: Optional[str] = None

class ExportRequest(BaseModel):
    session_id: str
    format: str

# ========== DATABASE OPERATIONS ==========

def create_session_db(name="New Chat"):
    """Create session in database"""
    session_id = str(uuid.uuid4())[:8]
    conn = get_db()
    c = conn.cursor()
    c.execute(
        "INSERT INTO sessions (id, name, created_at) VALUES (?, ?, ?)",
        (session_id, name, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()
    return session_id

def get_all_sessions():
    """Get all sessions from database"""
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT id, name, created_at FROM sessions ORDER BY created_at DESC")
    sessions = []
    for row in c.fetchall():
        # Get message count
        c2 = conn.cursor()
        c2.execute("SELECT COUNT(*) FROM messages WHERE session_id = ?", (row[0],))
        msg_count = c2.fetchone()[0]
        
        # Get document count
        c2.execute("SELECT COUNT(*) FROM documents WHERE session_id = ?", (row[0],))
        doc_count = c2.fetchone()[0]
        
        # Get document names
        c2.execute("SELECT filename FROM documents WHERE session_id = ?", (row[0],))
        docs = [r[0] for r in c2.fetchall()]
        
        sessions.append({
            "id": row[0],
            "name": row[1],
            "created_at": row[2],
            "messages": [],
            "document_count": doc_count,
            "documents": docs
        })
    conn.close()
    return sessions

def get_session_messages(session_id):
    """Get messages for a session"""
    conn = get_db()
    c = conn.cursor()
    c.execute(
        "SELECT role, content, timestamp, metadata FROM messages WHERE session_id = ? ORDER BY id ASC",
        (session_id,)
    )
    messages = []
    for row in c.fetchall():
        msg = {
            "role": row[0],
            "content": row[1],
            "timestamp": row[2]
        }
        if row[3]:
            msg["metadata"] = json.loads(row[3])
        messages.append(msg)
    conn.close()
    return messages

def get_session_documents(session_id):
    """Get documents for a session"""
    conn = get_db()
    c = conn.cursor()
    c.execute(
        "SELECT filename, content, chunks FROM documents WHERE session_id = ?",
        (session_id,)
    )
    documents = {}
    chunks = []
    for row in c.fetchall():
        documents[row[0]] = row[1]
        if row[2]:
            chunks.extend(json.loads(row[2]))
    conn.close()
    return documents, chunks

def save_message(session_id, role, content, metadata=None):
    """Save a message to database"""
    conn = get_db()
    c = conn.cursor()
    c.execute(
        "INSERT INTO messages (session_id, role, content, timestamp, metadata) VALUES (?, ?, ?, ?, ?)",
        (session_id, role, content, datetime.now().isoformat(), json.dumps(metadata) if metadata else None)
    )
    conn.commit()
    conn.close()

def save_document(session_id, filename, content, chunks):
    """Save a document to database"""
    conn = get_db()
    c = conn.cursor()
    c.execute(
        "INSERT INTO documents (session_id, filename, content, chunks) VALUES (?, ?, ?, ?)",
        (session_id, filename, content, json.dumps(chunks))
    )
    conn.commit()
    conn.close()

def delete_session_db(session_id):
    """Delete session and all related data"""
    conn = get_db()
    c = conn.cursor()
    c.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
    c.execute("DELETE FROM documents WHERE session_id = ?", (session_id,))
    c.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    conn.commit()
    conn.close()

# ========== SEARCH FUNCTION ==========
def search_documents(session_id, query, top_k=10):
    """Search across all documents in a session"""
    documents, chunks = get_session_documents(session_id)
    if not chunks:
        return [], "No documents loaded"
    
    query_words = set(query.lower().split())
    scored = []
    
    for chunk in chunks:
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

# ========== API ENDPOINTS ==========

@app.get("/")
async def home():
    try:
        with open("app_enhanced.html", "r") as f:
            return f.read()
    except:
        return HTMLResponse("<h1>🔐 Enclave</h1><p>Backend running with persistent storage</p>")

@app.get("/sessions")
async def get_sessions():
    sessions = get_all_sessions()
    return {"sessions": sessions}

@app.post("/session/new")
async def new_session():
    session_id = create_session_db(f"Chat {len(get_all_sessions())+1}")
    return {"session_id": session_id}

@app.get("/session/{session_id}")
async def get_session(session_id: str):
    messages = get_session_messages(session_id)
    documents, _ = get_session_documents(session_id)
    
    # Get session name
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT name FROM sessions WHERE id = ?", (session_id,))
    row = c.fetchone()
    conn.close()
    
    if not row:
        return {"error": "Session not found"}
    
    return {
        "id": session_id,
        "name": row[0],
        "messages": messages,
        "documents": list(documents.keys())
    }

@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    delete_session_db(session_id)
    return {"status": "deleted"}

@app.get("/insights/{session_id}")
async def get_insights(session_id: str):
    messages = get_session_messages(session_id)
    documents, _ = get_session_documents(session_id)
    
    questions = [m["content"] for m in messages if m["role"] == "user"]
    doc_names = list(documents.keys())
    
    topic_keywords = {
        "AI/ML": ["ai", "artificial", "intelligence", "machine", "learning"],
        "Security": ["security", "secure", "privacy", "data", "protection"],
        "Deployment": ["deploy", "container", "docker", "kubernetes", "server"],
        "Architecture": ["architecture", "design", "system", "structure"],
        "Language": ["language", "translation", "translate", "multi", "lingual"]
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
    
    return {
        "total_questions": len(questions),
        "total_messages": len(messages),
        "documents": doc_names,
        "document_count": len(doc_names),
        "topics": topic_counts,
        "question_types": question_types,
        "activity": activity,
        "top_questions": questions[-5:] if questions else []
    }

@app.post("/export")
async def export_chat(export_req: ExportRequest):
    messages = get_session_messages(export_req.session_id)
    
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT name FROM sessions WHERE id = ?", (export_req.session_id,))
    row = c.fetchone()
    conn.close()
    
    if not row:
        return {"error": "Session not found"}
    
    chat_name = row[0]
    
    if export_req.format == "pdf":
        return await export_pdf(chat_name, messages)
    elif export_req.format == "markdown":
        return await export_markdown(chat_name, messages)
    elif export_req.format == "text":
        return await export_text(chat_name, messages)
    else:
        return {"error": "Invalid format"}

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

@app.post("/ask")
async def ask_question(question: Question):
    session_id = question.session_id
    
    if not session_id:
        session_id = create_session_db("New Chat")
    
    # Check if session exists
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT id FROM sessions WHERE id = ?", (session_id,))
    if not c.fetchone():
        conn.close()
        session_id = create_session_db("New Chat")
    conn.close()
    
    documents, chunks = get_session_documents(session_id)
    
    if not chunks:
        return {"error": "No documents uploaded for this chat. Please upload a PDF first."}
    
    search_results, search_status = search_documents(session_id, question.question)
    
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
    
    # Save user message
    save_message(session_id, "user", question.question)
    
    # Save assistant message
    save_message(session_id, "assistant", answer, metadata)
    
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
    # Create new session
    session_id = create_session_db(f"Chat {len(get_all_sessions())+1}")
    
    processed = 0
    filenames = []
    all_chunks = []
    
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
                
                # Create chunks
                words = text.split()
                chunk_size = 400
                chunks = []
                for i in range(0, len(words), chunk_size):
                    chunk = ' '.join(words[i:i+chunk_size])
                    if chunk.strip():
                        chunks.append({
                            "text": chunk,
                            "filename": file.filename
                        })
                
                # Save to database
                save_document(session_id, file.filename, text, chunks)
                
                processed += 1
                filenames.append(file.filename)
                all_chunks.extend(chunks)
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
            "chunks_created": len(all_chunks)
        }
    else:
        return {"status": "error", "message": "No valid PDF files found"}

@app.get("/status")
async def get_status():
    sessions = get_all_sessions()
    total_docs = sum(s.get("document_count", 0) for s in sessions)
    
    return {
        "project": "Enclave",
        "version": "2.0.0",
        "status": "ready",
        "sessions": len(sessions),
        "security": "100% offline",
        "total_documents": total_docs,
        "storage": "SQLite (Persistent)"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
