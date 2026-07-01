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
import io
from collections import Counter, defaultdict

from summarization_agent import summarization_agent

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

# Create default session
default_session = create_session("Default Chat")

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

# ========== FIXED EXPORT FUNCTIONS ==========

def generate_pdf_bytes(chat_name, messages):
    """Generate PDF as bytes using reportlab (more reliable)"""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.lib.enums import TA_LEFT, TA_CENTER
        import io
        
        # Create buffer
        buffer = io.BytesIO()
        
        # Create document
        doc = SimpleDocTemplate(buffer, pagesize=letter,
                               rightMargin=72, leftMargin=72,
                               topMargin=72, bottomMargin=72)
        
        # Styles
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=16,
            alignment=TA_CENTER,
            spaceAfter=12
        )
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=12,
            spaceAfter=6
        )
        normal_style = ParagraphStyle(
            'CustomNormal',
            parent=styles['Normal'],
            fontSize=10,
            spaceAfter=6
        )
        
        # Build content
        story = []
        
        # Title
        story.append(Paragraph(f"Enclave Chat: {chat_name}", title_style))
        story.append(Spacer(1, 0.25*inch))
        story.append(Paragraph(f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", normal_style))
        story.append(Spacer(1, 0.25*inch))
        
        for m in messages:
            role = "User" if m["role"] == "user" else "Assistant"
            story.append(Paragraph(f"<b>{role}:</b>", heading_style))
            
            content = m["content"]
            content = re.sub(r'\*\*.*?\*\*', '', content)
            content = re.sub(r'\[PAGE.*?\]', '', content)
            
            # Split content into paragraphs
            for line in content.split('\n'):
                if line.strip():
                    story.append(Paragraph(line.strip(), normal_style))
            
            if m.get("metadata", {}).get("confidence"):
                story.append(Paragraph(f"<i>Confidence: {m['metadata']['confidence']}%</i>", normal_style))
            
            story.append(Spacer(1, 0.1*inch))
        
        # Build PDF
        doc.build(story)
        
        # Get value from buffer
        pdf_bytes = buffer.getvalue()
        buffer.close()
        
        return pdf_bytes
        
    except Exception as e:
        logger.error(f"PDF generation error with reportlab: {str(e)}")
        # Fallback to FPDF
        return generate_pdf_fallback(chat_name, messages)

def generate_pdf_fallback(chat_name, messages):
    """Fallback PDF generation using FPDF"""
    try:
        from fpdf import FPDF
        
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, f"Enclave Chat: {chat_name}", ln=True)
        pdf.set_font("Helvetica", "I", 10)
        pdf.cell(0, 6, f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
        pdf.ln(5)
        
        for m in messages:
            role = "User" if m["role"] == "user" else "Assistant"
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 8, f"{role}:", ln=True)
            pdf.set_font("Helvetica", "", 11)
            
            content = m["content"]
            content = re.sub(r'\*\*.*?\*\*', '', content)
            content = re.sub(r'\[PAGE.*?\]', '', content)
            
            for line in content.split('\n'):
                if line.strip():
                    pdf.multi_cell(0, 6, line.strip())
            
            if m.get("metadata", {}).get("confidence"):
                pdf.set_font("Helvetica", "I", 9)
                pdf.cell(0, 5, f"Confidence: {m['metadata']['confidence']}%", ln=True)
            
            pdf.ln(3)
        
        return pdf.output(dest='S').encode('latin1')
    except Exception as e:
        logger.error(f"FPDF fallback error: {str(e)}")
        return None

def generate_md_content(chat_name, messages):
    """Generate Markdown content"""
    md = f"# Enclave Chat: {chat_name}\n\n"
    md += f"*Exported on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n\n---\n\n"
    
    for m in messages:
        role = "👤 User" if m["role"] == "user" else "🤖 Assistant"
        md += f"### {role}\n\n"
        content = m["content"]
        content = re.sub(r'\*\*.*?\*\*', '', content)
        content = re.sub(r'\[PAGE.*?\]', '', content)
        md += f"{content}\n\n"
        if m.get("metadata", {}).get("confidence"):
            md += f"*Confidence: {m['metadata']['confidence']}%*\n\n"
        md += "---\n\n"
    
    return md

def generate_txt_content(chat_name, messages):
    """Generate plain text content"""
    txt = f"ENCLAVE CHAT: {chat_name}\n"
    txt += f"Exported on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    txt += "=" * 50 + "\n\n"
    
    for m in messages:
        role = "User" if m["role"] == "user" else "Assistant"
        content = m["content"]
        content = re.sub(r'\*\*.*?\*\*', '', content)
        content = re.sub(r'\[PAGE.*?\]', '', content)
        txt += f"[{role}]\n{content}\n"
        if m.get("metadata", {}).get("confidence"):
            txt += f"Confidence: {m['metadata']['confidence']}%\n"
        txt += "-" * 30 + "\n"
    
    return txt

# ========== API ENDPOINTS ==========

@app.get("/", response_class=HTMLResponse)
async def home():
    try:
        with open("app_enhanced.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except:
        return HTMLResponse(content="<h1>🔐 Enclave</h1><p>Loading...</p>")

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
    """Export chat in various formats"""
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
            pdf_bytes = generate_pdf_bytes(chat_name, messages)
            if pdf_bytes:
                return Response(
                    content=pdf_bytes,
                    media_type="application/pdf",
                    headers={
                        "Content-Disposition": f"attachment; filename={safe_name}.pdf",
                        "Content-Type": "application/pdf"
                    }
                )
            else:
                return JSONResponse({"error": "PDF generation failed"}, status_code=500)
        
        elif export_req.format == "markdown":
            md_content = generate_md_content(chat_name, messages)
            return Response(
                content=md_content.encode('utf-8'),
                media_type="text/markdown",
                headers={
                    "Content-Disposition": f"attachment; filename={safe_name}.md",
                    "Content-Type": "text/markdown; charset=utf-8"
                }
            )
        
        elif export_req.format == "text":
            txt_content = generate_txt_content(chat_name, messages)
            return Response(
                content=txt_content.encode('utf-8'),
                media_type="text/plain",
                headers={
                    "Content-Disposition": f"attachment; filename={safe_name}.txt",
                    "Content-Type": "text/plain; charset=utf-8"
                }
            )
        
        else:
            return JSONResponse({"error": f"Invalid format"}, status_code=400)
            
    except Exception as e:
        logger.error(f"Export error: {str(e)}")
        return JSONResponse({"error": f"Export failed: {str(e)}"}, status_code=500)

@app.post("/summarize")
async def summarize_chat(summarize_req: SummarizeRequest):
    session = all_sessions.get(summarize_req.session_id)
    if not session:
        return {"error": "Session not found"}
    
    messages = session.get("messages", [])
    if not messages:
        return {"error": "No messages to summarize"}
    
    result = summarization_agent.summarize_chat(messages)
    result["chat_name"] = session.get("name", "Chat")
    result["session_id"] = summarize_req.session_id
    
    return result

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
        "summarization": "active"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
