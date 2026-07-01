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
import json
from collections import Counter
from fpdf import FPDF
import markdown

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Enclave")

# Store documents per session
session_documents = {}  # session_id -> {documents: [], search_agent: SearchAgent}
chat_sessions = {}
question_history = []
topic_tags = []

class Question(BaseModel):
    question: str
    top_k: int = 3
    language: str = "en"
    session_id: Optional[str] = None

class ExportRequest(BaseModel):
    session_id: str
    format: str

# ========== SEARCH AGENT (Per Session) ==========
class SearchAgent:
    def __init__(self):
        self.documents = {}  # filename -> chunks
        self.all_chunks = []  # all chunks with metadata
        self.filenames = []
    
    def process_document(self, file_path, filename):
        try:
            text = self.extract_text(file_path)
            chunks = self.chunk_text(text)
            
            self.documents[filename] = {
                "text": text,
                "chunks": chunks,
                "chunk_count": len(chunks),
                "filename": filename
            }
            
            for i, chunk in enumerate(chunks):
                self.all_chunks.append({
                    "text": chunk,
                    "filename": filename,
                    "chunk_index": i,
                    "page": self.get_page_number(chunk)
                })
            
            self.filenames = list(self.documents.keys())
            return {"status": "success", "chunks": len(chunks), "filename": filename}
        except Exception as e:
            return {"status": "error", "error": str(e)}
    
    def extract_text(self, file_path):
        text = ""
        with open(file_path, 'rb') as file:
            pdf = PyPDF2.PdfReader(file)
            for page_num, page in enumerate(pdf.pages):
                text += f"\n[PAGE {page_num + 1}]\n{page.extract_text()}\n"
        return text
    
    def get_page_number(self, chunk):
        match = re.search(r'\[PAGE\s+(\d+)\]', chunk)
        return int(match.group(1)) if match else None
    
    def chunk_text(self, text, chunk_size=400):
        chunks = []
        current = []
        size = 0
        for line in text.split('\n'):
            if line.strip():
                words = len(line.split())
                if size + words > chunk_size:
                    chunks.append('\n'.join(current))
                    current = [line]
                    size = words
                else:
                    current.append(line)
                    size += words
        if current:
            chunks.append('\n'.join(current))
        return chunks
    
    def search(self, query, top_k=15):
        """Search across ALL documents in this session"""
        if not self.all_chunks:
            return [], "No documents loaded"
        
        query_words = set(query.lower().split())
        scored = []
        
        for item in self.all_chunks:
            chunk_lower = item["text"].lower()
            score = 0
            for word in query_words:
                if word in chunk_lower:
                    score += 1
            if len(query_words) > 1:
                phrase_score = sum(1 for word in query_words if word in chunk_lower)
                if phrase_score == len(query_words):
                    score += 5
            
            if score > 0:
                scored.append({
                    "text": item["text"],
                    "filename": item["filename"],
                    "page": item["page"],
                    "score": score,
                    "chunk_index": item["chunk_index"]
                })
        
        scored.sort(key=lambda x: x["score"], reverse=True)
        results = scored[:max(15, len(scored))]
        
        if results:
            doc_count = len(set(r['filename'] for r in results))
            return results, f"Found {len(results)} matches across {doc_count} documents"
        else:
            return [], "No relevant information found"
    
    def get_document_names(self):
        return self.filenames
    
    def get_document_summary(self, filename):
        if filename in self.documents:
            text = self.documents[filename]["text"]
            return text[:300] + "..." if len(text) > 300 else text
        return "Document not found"
    
    def get_suggestions(self, query, max_suggestions=5):
        if not self.all_chunks:
            return []
        
        query_words = set(query.lower().split())
        suggestions = []
        
        for item in self.all_chunks[:30]:
            chunk_lower = item["text"].lower()
            if any(word in chunk_lower for word in query_words):
                sentences = re.split(r'[.!?]+', item["text"])
                for sentence in sentences:
                    sentence = sentence.strip()
                    if len(sentence) > 10 and any(word in sentence.lower() for word in query_words):
                        words = sentence.split()
                        if len(words) > 5:
                            for i, word in enumerate(words):
                                if word.lower() in query_words:
                                    start = max(0, i - 3)
                                    end = min(len(words), i + 4)
                                    phrase = ' '.join(words[start:end])
                                    if len(phrase) > 10 and phrase not in [s['text'] for s in suggestions]:
                                        suggestions.append({
                                            'text': phrase + '...',
                                            'full': sentence,
                                            'filename': item["filename"]
                                        })
                                        if len(suggestions) >= max_suggestions:
                                            return suggestions
        return suggestions

class SynthesisAgent:
    def synthesize(self, question, search_results):
        if not search_results:
            return "I couldn't find relevant information to answer your question."
        
        # Group results by document
        docs = {}
        for r in search_results:
            filename = r.get("filename", "Unknown")
            if filename not in docs:
                docs[filename] = []
            docs[filename].append(r["text"])
        
        response_parts = []
        
        # Check if user wants per-document summary
        if any(word in question.lower() for word in ["each", "per", "every", "all", "one line", "one liner", "summary of each"]):
            for filename, chunks in docs.items():
                best_chunk = chunks[0] if chunks else "No relevant content"
                clean_chunk = best_chunk.replace("[PAGE", "").replace("]", "").strip()
                # Get first 200 chars as summary
                if len(clean_chunk) > 250:
                    clean_chunk = clean_chunk[:250] + "..."
                response_parts.append(f"📄 **{filename}**: {clean_chunk}")
        
        # If not per-document, combine top results
        else:
            for filename, chunks in list(docs.items())[:3]:
                best_chunk = chunks[0] if chunks else "No relevant content"
                clean_chunk = best_chunk.replace("[PAGE", "").replace("]", "").strip()
                if len(clean_chunk) > 300:
                    clean_chunk = clean_chunk[:300] + "..."
                response_parts.append(f"From **{filename}**: {clean_chunk}")
        
        if response_parts:
            return "\n\n".join(response_parts)
        else:
            return "I couldn't find relevant information to answer your question."

class ValidatorAgent:
    def validate(self, question, answer, search_results):
        if not search_results:
            return {"valid": False, "message": "No relevant information found"}
        if "couldn't find" in answer.lower():
            return {"valid": False, "message": "Answer not found"}
        doc_count = len(set(r.get('filename', 'Unknown') for r in search_results))
        return {"valid": True, "message": f"Answer based on {doc_count} documents", "confidence": 0.7}

class AgentSwarm:
    def analyze_complexity(self, question):
        words = len(question.split())
        return "complex" if words > 15 else "moderate" if words > 8 else "simple"
    
    def get_agents(self, question):
        complexity = self.analyze_complexity(question)
        if complexity == "simple":
            return 1, ["searcher_synthesizer"]
        elif complexity == "moderate":
            return 2, ["searcher", "synthesizer"]
        else:
            return 5, ["searcher_1", "searcher_2", "searcher_3", "synthesizer", "validator"]

class AnomalyDetector:
    def detect(self, search_results, answer):
        anomalies = []
        severity = "none"
        if not search_results and len(answer.split()) > 20:
            anomalies.append({"type": "hallucination_risk", "message": "Long answer without sources"})
            severity = "high"
        return {"anomalies": anomalies, "severity": severity, "should_interrupt": severity == "high"}

class ConfidenceScorer:
    def calculate(self, search_results, answer):
        if not search_results:
            return {
                "percentage": 0, 
                "label": "Very Low", 
                "level": "very_low",
                "breakdown": {
                    "source_relevance": 0,
                    "answer_consistency": 0,
                    "source_count": 0,
                    "document_count": 0
                }
            }
        
        source_count = len(search_results)
        doc_count = len(set(r.get('filename', 'Unknown') for r in search_results))
        
        source_score = min(1.0, source_count / 5)
        doc_score = min(1.0, doc_count / 3)
        
        if answer:
            answer_words = len(answer.split())
            consistency = min(1.0, answer_words / 50) if answer_words > 0 else 0
        else:
            consistency = 0
        
        overall = (source_score * 0.4) + (doc_score * 0.3) + (consistency * 0.3)
        percentage = round(overall * 100, 1)
        
        if percentage >= 80:
            label = "Very High"
            level = "very_high"
        elif percentage >= 60:
            label = "High"
            level = "high"
        elif percentage >= 40:
            label = "Medium"
            level = "medium"
        elif percentage >= 20:
            label = "Low"
            level = "low"
        else:
            label = "Very Low"
            level = "very_low"
        
        return {
            "percentage": percentage,
            "label": label,
            "level": level,
            "breakdown": {
                "source_relevance": round(source_score * 100, 1),
                "answer_consistency": round(consistency * 100, 1),
                "source_count": source_count,
                "document_count": doc_count
            }
        }

synthesis_agent = SynthesisAgent()
validator_agent = ValidatorAgent()
agent_swarm = AgentSwarm()
anomaly_detector = AnomalyDetector()
confidence_scorer = ConfidenceScorer()

def create_session(name="New Chat"):
    session_id = str(uuid.uuid4())[:8]
    chat_sessions[session_id] = {
        "id": session_id,
        "name": name,
        "created_at": datetime.now().isoformat(),
        "messages": [],
        "documents": {}  # Store document info per session
    }
    # Create a new search agent for this session
    session_documents[session_id] = SearchAgent()
    return session_id

def get_session_agent(session_id):
    """Get or create search agent for a session"""
    if session_id not in session_documents:
        session_documents[session_id] = SearchAgent()
    return session_documents[session_id]

# ========== API ENDPOINTS ==========

@app.get("/", response_class=HTMLResponse)
async def home():
    with open("app_enhanced.html", "r") as f:
        return f.read()

@app.get("/sessions")
async def get_sessions():
    return {"sessions": list(chat_sessions.values())}

@app.post("/session/new")
async def new_session():
    session_id = create_session(f"Chat {len(chat_sessions)+1}")
    return {"session_id": session_id}

@app.get("/session/{session_id}")
async def get_session(session_id: str):
    session = chat_sessions.get(session_id)
    if not session:
        return {"error": "Session not found"}
    return session

@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    if session_id in chat_sessions:
        del chat_sessions[session_id]
        if session_id in session_documents:
            del session_documents[session_id]
    return {"status": "deleted"}

@app.get("/suggestions/{session_id}/{query}")
async def get_suggestions(session_id: str, query: str):
    if session_id not in session_documents:
        return {"suggestions": []}
    agent = session_documents[session_id]
    suggestions = agent.get_suggestions(query)
    return {"suggestions": suggestions}

@app.get("/insights/{session_id}")
async def get_insights(session_id: str):
    session = chat_sessions.get(session_id)
    if not session:
        return {"error": "Session not found"}
    
    messages = session.get("messages", [])
    questions = [m["content"] for m in messages if m["role"] == "user"]
    
    topic_keywords = {
        "AI/ML": ["ai", "artificial", "intelligence", "machine", "learning", "neural", "deep", "model"],
        "Security": ["security", "secure", "privacy", "data", "protection", "encryption", "auth"],
        "Deployment": ["deploy", "container", "docker", "kubernetes", "server", "cloud", "host"],
        "Architecture": ["architecture", "design", "system", "structure", "component", "service"],
        "Language": ["language", "translation", "translate", "multi", "lingual"],
        "Performance": ["speed", "fast", "performance", "efficient", "optimize", "load"]
    }
    
    topic_counts = {topic: 0 for topic in topic_keywords}
    all_text = " ".join(questions)
    
    for topic, keywords in topic_keywords.items():
        for keyword in keywords:
            if keyword in all_text.lower():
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
    
    from collections import defaultdict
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
        "topics": topic_counts,
        "question_types": question_types,
        "activity": activity,
        "confidence_over_time": confidence_over_time,
        "top_questions": questions[-5:] if questions else []
    }

@app.post("/export")
async def export_chat(export_req: ExportRequest):
    session = chat_sessions.get(export_req.session_id)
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
    session_id = question.session_id or create_session("New Chat")
    
    # Get the session's search agent
    search_agent = get_session_agent(session_id)
    
    # Check if documents exist for this session
    if not search_agent.all_chunks:
        return {"error": "No documents uploaded for this chat. Please upload a PDF first."}
    
    global question_history
    question_history.append(question.question)
    
    search_results, search_status = search_agent.search(question.question, top_k=15)
    
    if search_results:
        answer = synthesis_agent.synthesize(question.question, search_results)
    else:
        answer = "I couldn't find relevant information to answer your question."
    
    anomaly_result = anomaly_detector.detect(search_results, answer)
    if anomaly_result["should_interrupt"]:
        answer = "⚠️ Anomaly detected. Please rephrase your question."
    
    validation = validator_agent.validate(question.question, answer, search_results)
    confidence = confidence_scorer.calculate(search_results, answer)
    agent_count, agent_roles = agent_swarm.get_agents(question.question)
    complexity = agent_swarm.analyze_complexity(question.question)
    
    doc_count = len(set(r.get('filename', 'Unknown') for r in search_results)) if search_results else 0
    
    final_answer = answer if validation["valid"] else f"⚠️ {validation['message']}. Based on the document: {answer}"
    if not search_results:
        final_answer = f"⚠️ The document does not contain information about: '{question.question}'"
    
    chat_sessions[session_id]["messages"].append({"role": "user", "content": question.question, "timestamp": datetime.now().isoformat()})
    chat_sessions[session_id]["messages"].append({
        "role": "assistant", 
        "content": final_answer, 
        "timestamp": datetime.now().isoformat(), 
        "metadata": {
            "confidence": confidence["percentage"], 
            "sources": len(search_results),
            "documents": doc_count,
            "breakdown": confidence["breakdown"]
        }
    })
    
    return {
        "final_answer": final_answer,
        "confidence": confidence,
        "sources_found": len(search_results),
        "documents_found": doc_count,
        "validation_valid": validation["valid"],
        "validation_message": validation["message"],
        "agent_count": agent_count,
        "agent_roles": agent_roles,
        "complexity": complexity,
        "anomalies": anomaly_result["anomalies"],
        "session_id": session_id
    }

@app.post("/upload-multiple")
async def upload_multiple_files(
    files: List[UploadFile] = File(...),
    session_id: Optional[str] = None
):
    # Use provided session or create new one
    if session_id is None or session_id not in chat_sessions:
        session_id = create_session("New Chat")
    
    # Get or create search agent for this session
    search_agent = get_session_agent(session_id)
    
    processed = 0
    errors = []
    filenames = []
    
    for file in files:
        if file.filename.endswith('.pdf'):
            try:
                file_path = f"/app/data/{session_id}_{file.filename}"
                with open(file_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)
                
                result = search_agent.process_document(file_path, file.filename)
                if result["status"] == "success":
                    processed += 1
                    filenames.append(file.filename)
                else:
                    errors.append(f"{file.filename}: {result.get('error', 'Unknown error')}")
            except Exception as e:
                errors.append(f"{file.filename}: {str(e)}")
    
    # Update session with document info
    if session_id in chat_sessions:
        chat_sessions[session_id]["documents"] = {
            "filenames": filenames,
            "count": processed
        }
    
    if processed > 0:
        return {
            "status": "success", 
            "message": f"Processed {processed} documents successfully",
            "files_processed": processed,
            "total_documents": len(search_agent.documents),
            "filenames": filenames,
            "session_id": session_id,
            "errors": errors if errors else None
        }
    else:
        return {"status": "error", "message": "No valid PDF files found", "errors": errors}

@app.get("/status")
async def get_status():
    total_docs = 0
    for session_id, agent in session_documents.items():
        total_docs += len(agent.documents)
    
    return {
        "project": "Enclave", 
        "version": "2.0.0", 
        "status": "ready", 
        "sessions": len(chat_sessions), 
        "security": "100% offline",
        "total_documents": total_docs,
        "active_sessions": len(session_documents)
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
