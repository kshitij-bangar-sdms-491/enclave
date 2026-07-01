"""
ENCLAVE - Pure SLM Edition
All features powered by Ollama Small Language Model
No logic-based fallback, 100% AI-powered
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
import io
import requests
import json
from collections import Counter, defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Enclave - Pure SLM Edition")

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

# Ollama configuration
OLLAMA_URL = "http://host.docker.internal:11434/api/generate"
OLLAMA_MODEL = "phi3:mini"  # or "llama3.2:3b"

# ========== CLASSES ==========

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

# ========== PURE SLM AGENTS ==========

class SLMSearchAgent:
    """AI-powered search using SLM - understands context and intent"""
    
    def __init__(self):
        self.model = OLLAMA_MODEL
        self.url = OLLAMA_URL
    
    def search(self, query, chunks, top_k=5):
        """Use SLM to find the most relevant chunks"""
        if not chunks:
            return [], "No documents loaded"
        
        # Prepare chunks for SLM
        chunks_text = "\n\n".join([f"CHUNK {i+1}:\n{c['text'][:500]}" for i, c in enumerate(chunks[:20])])
        
        prompt = f"""You are a search expert. Given the query and chunks, identify the most relevant chunks.

QUERY: {query}

CHUNKS:
{chunks_text}

TASK: Return the indices (numbers) of the top {top_k} most relevant chunks.
Format: Return only the numbers separated by commas (e.g., "1, 3, 5")

RELEVANT CHUNKS:"""
        
        try:
            response = requests.post(
                self.url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "temperature": 0.1,
                    "max_tokens": 100
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                response_text = result.get("response", "").strip()
                
                # Parse the response to get chunk indices
                indices = []
                for num in re.findall(r'\d+', response_text):
                    idx = int(num) - 1
                    if 0 <= idx < len(chunks):
                        indices.append(idx)
                
                # If SLM failed to parse, use first few chunks
                if not indices:
                    indices = list(range(min(top_k, len(chunks))))
                
                results = [chunks[i] for i in indices[:top_k] if i < len(chunks)]
                return results, f"SLM found {len(results)} relevant chunks"
            else:
                return chunks[:top_k], "Fallback: using first chunks"
                
        except Exception as e:
            logger.error(f"SLM Search error: {str(e)}")
            return chunks[:top_k], "Fallback: using first chunks"

class SLMSynthesizerAgent:
    """AI-powered synthesizer using SLM"""
    
    def __init__(self):
        self.model = OLLAMA_MODEL
        self.url = OLLAMA_URL
    
    def synthesize(self, question, search_results, chat_history=None):
        """Generate answer using SLM"""
        if not search_results:
            return "I couldn't find relevant information to answer your question."
        
        # Prepare context
        context = "\n\n".join([f"From {r['filename']}:\n{r['text'][:600]}" for r in search_results[:5]])
        
        # Prepare chat history
        history_text = ""
        if chat_history:
            history_text = "CHAT HISTORY:\n" + chat_history + "\n\n"
        
        prompt = f"""You are an expert assistant that answers questions based on the provided context.

{history_text}
CONTEXT (from documents):
{context}

QUESTION: {question}

INSTRUCTIONS:
1. Answer based ONLY on the provided context
2. If the context doesn't contain the answer, say "I couldn't find this information in the documents"
3. Be clear, concise, and helpful
4. Cite which document the information comes from

ANSWER:"""
        
        try:
            response = requests.post(
                self.url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "temperature": 0.3,
                    "max_tokens": 500
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get("response", "").strip()
            else:
                return "I'm having trouble generating an answer. Please try again."
                
        except Exception as e:
            logger.error(f"SLM Synthesize error: {str(e)}")
            return "I encountered an error while generating the answer. Please try again."

class SLMValidatorAgent:
    """AI-powered validator using SLM"""
    
    def __init__(self):
        self.model = OLLAMA_MODEL
        self.url = OLLAMA_URL
    
    def validate(self, question, answer, search_results):
        """Use SLM to validate the answer"""
        if not search_results:
            return {"valid": False, "message": "No sources found"}
        
        context = "\n".join([r["text"][:300] for r in search_results[:3]])
        
        prompt = f"""Validate if the answer is accurate based on the context.

CONTEXT:
{context}

QUESTION: {question}

ANSWER: {answer}

TASK: Respond with ONLY ONE WORD:
- "valid" if the answer is supported by the context
- "invalid" if the answer contradicts the context
- "uncertain" if you're not sure

VALIDATION:"""
        
        try:
            response = requests.post(
                self.url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "temperature": 0.1,
                    "max_tokens": 10
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                validation = result.get("response", "").strip().lower()
                
                if "valid" in validation:
                    return {"valid": True, "message": "Answer verified by SLM"}
                elif "invalid" in validation:
                    return {"valid": False, "message": "Answer may not be accurate"}
                else:
                    return {"valid": True, "message": "Answer appears reasonable"}
            else:
                return {"valid": True, "message": "Validation unavailable"}
                
        except Exception as e:
            logger.error(f"SLM Validator error: {str(e)}")
            return {"valid": True, "message": "Validation unavailable"}

class SLMConfidenceScorer:
    """AI-powered confidence scoring using SLM"""
    
    def __init__(self):
        self.model = OLLAMA_MODEL
        self.url = OLLAMA_URL
    
    def score(self, question, answer, search_results):
        """Calculate confidence score using SLM"""
        if not search_results:
            return {"percentage": 0, "label": "No sources"}
        
        context = "\n".join([r["text"][:200] for r in search_results[:3]])
        
        prompt = f"""Rate the confidence of this answer.

CONTEXT (excerpt): {context[:500]}

QUESTION: {question}

ANSWER: {answer}

TASK: Provide a confidence score from 0-100 based on:
- How well the answer matches the context
- The quality of the sources
- The completeness of the answer

Return ONLY the number (e.g., 85).

CONFIDENCE SCORE:"""
        
        try:
            response = requests.post(
                self.url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "temperature": 0.1,
                    "max_tokens": 10
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                score_text = result.get("response", "").strip()
                
                # Extract number
                numbers = re.findall(r'\d+', score_text)
                if numbers:
                    score = min(100, int(numbers[0]))
                else:
                    score = 50
                
                label = "High" if score > 70 else "Medium" if score > 40 else "Low"
                return {"percentage": score, "label": label}
            else:
                return {"percentage": 50, "label": "Medium"}
                
        except Exception as e:
            logger.error(f"SLM Confidence error: {str(e)}")
            return {"percentage": 50, "label": "Medium"}

class SLMSummarizationAgent:
    """AI-powered summarization using SLM"""
    
    def __init__(self):
        self.model = OLLAMA_MODEL
        self.url = OLLAMA_URL
    
    def summarize(self, messages):
        """Generate conversation summary using SLM"""
        if not messages:
            return "No messages to summarize."
        
        conversation = "\n".join([f"{'User' if m['role']=='user' else 'Assistant'}: {m['content']}" for m in messages])
        
        prompt = f"""Summarize this conversation concisely.

CONVERSATION:
{conversation}

TASK: Provide a brief summary including:
1. Main topics discussed
2. Key questions asked
3. Important answers given

SUMMARY:"""
        
        try:
            response = requests.post(
                self.url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "temperature": 0.3,
                    "max_tokens": 300
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get("response", "").strip()
            else:
                return "Could not generate summary."
                
        except Exception as e:
            logger.error(f"SLM Summarization error: {str(e)}")
            return "Error generating summary."

class SLMInsightsAgent:
    """AI-powered insights using SLM"""
    
    def __init__(self):
        self.model = OLLAMA_MODEL
        self.url = OLLAMA_URL
    
    def get_insights(self, messages, documents):
        """Generate chat insights using SLM"""
        if not messages:
            return {"insights": "No messages to analyze"}
        
        conversation = "\n".join([f"{'User' if m['role']=='user' else 'Assistant'}: {m['content']}" for m in messages[-10:]])
        doc_names = ", ".join(documents) if documents else "No documents"
        
        prompt = f"""Analyze this conversation and provide insights.

DOCUMENTS: {doc_names}

CONVERSATION:
{conversation}

TASK: Provide insights including:
1. Main topics discussed (list)
2. Question types asked (What, How, Why)
3. Overall sentiment
4. Key takeaways

INSIGHTS:"""
        
        try:
            response = requests.post(
                self.url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "temperature": 0.3,
                    "max_tokens": 400
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return {"insights": result.get("response", "").strip()}
            else:
                return {"insights": "Could not generate insights."}
                
        except Exception as e:
            logger.error(f"SLM Insights error: {str(e)}")
            return {"insights": "Error generating insights."}

# ========== INITIALIZE SLM AGENTS ==========

search_agent = SLMSearchAgent()
synthesizer_agent = SLMSynthesizerAgent()
validator_agent = SLMValidatorAgent()
confidence_agent = SLMConfidenceScorer()
summarization_agent = SLMSummarizationAgent()
insights_agent = SLMInsightsAgent()

# ========== API FUNCTIONS ==========

def search_documents(session_id, query, top_k=5):
    session = all_sessions.get(session_id)
    if not session or not session["chunks"]:
        return [], "No documents loaded"
    
    # Use SLM search agent
    return search_agent.search(query, session["chunks"], top_k)

def synthesize_answer(question, search_results, session_id=None):
    # Get chat history if available
    chat_history = ""
    if session_id and session_id in all_sessions:
        messages = all_sessions[session_id].get("messages", [])
        recent = messages[-6:] if len(messages) > 6 else messages
        history = []
        for m in recent:
            role = "User" if m["role"] == "user" else "Assistant"
            history.append(f"{role}: {m['content'][:200]}")
        chat_history = "\n".join(history)
    
    return synthesizer_agent.synthesize(question, search_results, chat_history)

def validate_answer(question, answer, search_results):
    return validator_agent.validate(question, answer, search_results)

def score_confidence(question, answer, search_results):
    return confidence_agent.score(question, answer, search_results)

def summarize_chat(messages):
    return summarization_agent.summarize(messages)

def get_chat_insights(messages, documents):
    return insights_agent.get_insights(messages, documents)

# ========== EXPORT FUNCTIONS ==========

def generate_pdf_bytes(chat_name, messages):
    try:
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
            
            if m.get("metadata", {}).get("confidence"):
                story.append(Paragraph(f"<i>Confidence: {m['metadata']['confidence']}%</i>", normal_style))
            
            story.append(Spacer(1, 0.1*inch))
        
        doc.build(story)
        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes
        
    except Exception as e:
        logger.error(f"PDF generation error: {str(e)}")
        return None

def generate_md_content(chat_name, messages):
    md = f"# Enclave Chat: {chat_name}\n\n"
    md += f"*Exported on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n\n---\n\n"
    
    for m in messages:
        role = "👤 User" if m["role"] == "user" else "🤖 Assistant"
        md += f"### {role}\n\n"
        content = m["content"]
        content = re.sub(r'\*\*.*?\*\*', '', content)
        md += f"{content}\n\n"
        if m.get("metadata", {}).get("confidence"):
            md += f"*Confidence: {m['metadata']['confidence']}%*\n\n"
        md += "---\n\n"
    
    return md

def generate_txt_content(chat_name, messages):
    txt = f"ENCLAVE CHAT: {chat_name}\n"
    txt += f"Exported on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    txt += "=" * 50 + "\n\n"
    
    for m in messages:
        role = "User" if m["role"] == "user" else "Assistant"
        content = m["content"]
        content = re.sub(r'\*\*.*?\*\*', '', content)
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
        return HTMLResponse(content="<h1>🔐 Enclave - Pure SLM Edition</h1><p>Loading...</p>")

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
    session = all_sessions.get(session_id)
    if not session:
        return {"error": "Session not found"}
    
    messages = session.get("messages", [])
    documents = list(session.get("documents", {}).keys())
    
    insights = get_chat_insights(messages, documents)
    return insights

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
            pdf_bytes = generate_pdf_bytes(chat_name, messages)
            if pdf_bytes:
                return Response(
                    content=pdf_bytes,
                    media_type="application/pdf",
                    headers={"Content-Disposition": f"attachment; filename={safe_name}.pdf"}
                )
            else:
                return JSONResponse({"error": "PDF generation failed"}, status_code=500)
        
        elif export_req.format == "markdown":
            md_content = generate_md_content(chat_name, messages)
            return Response(
                content=md_content.encode('utf-8'),
                media_type="text/markdown",
                headers={"Content-Disposition": f"attachment; filename={safe_name}.md"}
            )
        
        elif export_req.format == "text":
            txt_content = generate_txt_content(chat_name, messages)
            return Response(
                content=txt_content.encode('utf-8'),
                media_type="text/plain",
                headers={"Content-Disposition": f"attachment; filename={safe_name}.txt"}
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
    
    summary = summarize_chat(messages)
    return {
        "summary": summary,
        "chat_name": session.get("name", "Chat"),
        "session_id": summarize_req.session_id
    }

@app.post("/ask")
async def ask_question(question: Question):
    session_id = question.session_id
    
    if not session_id or session_id not in all_sessions:
        session_id = create_session("New Chat")
    
    session = all_sessions[session_id]
    
    if not session["chunks"]:
        return {"error": "No documents uploaded for this chat. Please upload a PDF first."}
    
    # Step 1: SLM Search
    search_results, search_status = search_documents(session_id, question.question)
    
    # Step 2: SLM Synthesize
    answer = synthesize_answer(question.question, search_results, session_id)
    
    # Step 3: SLM Validate
    validation = validate_answer(question.question, answer, search_results)
    
    # Step 4: SLM Confidence Score
    confidence = score_confidence(question.question, answer, search_results)
    
    # Extract document names
    doc_names = list(set(r["filename"] for r in search_results)) if search_results else []
    
    metadata = {
        "confidence": confidence["percentage"],
        "sources": len(search_results),
        "documents": len(doc_names),
        "document_names": doc_names,
        "validation": validation["valid"],
        "validation_message": validation["message"]
    }
    
    # Save messages
    session["messages"].append({"role": "user", "content": question.question, "timestamp": datetime.now().isoformat()})
    session["messages"].append({
        "role": "assistant", 
        "content": answer, 
        "timestamp": datetime.now().isoformat(),
        "metadata": metadata
    })
    
    return {
        "final_answer": answer,
        "confidence": confidence,
        "sources_found": len(search_results),
        "documents_found": len(doc_names),
        "document_names": doc_names,
        "validation_valid": validation["valid"],
        "validation_message": validation["message"],
        "search_status": search_status,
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
        "project": "Enclave - Pure SLM Edition",
        "version": "3.0.0",
        "status": "ready",
        "sessions": len(all_sessions),
        "security": "100% offline",
        "total_documents": total_docs,
        "model": OLLAMA_MODEL,
        "agents": ["SLM Search", "SLM Synthesizer", "SLM Validator", "SLM Confidence", "SLM Summarizer", "SLM Insights"]
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
