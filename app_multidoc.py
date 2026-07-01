from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Enclave")

# Global storage with multi-document support
session_documents = {}  # session_id -> list of filenames
session_agents = {}  # session_id -> SearchAgent
chat_sessions = {}

class Question(BaseModel):
    question: str
    top_k: int = 3
    language: str = "en"
    session_id: Optional[str] = None

# ========== SEARCH AGENT (Multi-Document) ==========
class SearchAgent:
    def __init__(self):
        self.documents = {}  # filename -> {text, chunks}
        self.all_chunks = []  # all chunks with metadata
        self.filenames = []
    
    def process_document(self, file_path, filename):
        try:
            text = self.extract_text(file_path)
            chunks = self.chunk_text(text)
            
            self.documents[filename] = {
                "text": text,
                "chunks": chunks,
                "chunk_count": len(chunks)
            }
            
            for i, chunk in enumerate(chunks):
                page_match = re.search(r'\[PAGE\s+(\d+)\]', chunk)
                page = int(page_match.group(1)) if page_match else None
                self.all_chunks.append({
                    "text": chunk,
                    "filename": filename,
                    "chunk_index": i,
                    "page": page
                })
            
            if filename not in self.filenames:
                self.filenames.append(filename)
            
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
    
    def search(self, query, top_k=20):
        """Search across ALL documents"""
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
                    "score": score
                })
        
        scored.sort(key=lambda x: x["score"], reverse=True)
        results = scored[:max(top_k, len(scored))]
        
        if results:
            doc_count = len(set(r['filename'] for r in results))
            return results, f"Found {len(results)} matches across {doc_count} documents"
        else:
            return [], "No relevant information found"
    
    def get_document_count(self):
        return len(self.documents)
    
    def get_filenames(self):
        return self.filenames
    
    def get_document_summary(self, filename):
        if filename in self.documents:
            text = self.documents[filename]["text"]
            # Get first 300 chars as summary
            return text[:300] + "..." if len(text) > 300 else text
        return "Document not found"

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
        
        # If user wants summary of each document
        if any(word in question.lower() for word in ["each", "per", "every", "all", "one line", "one liner", "summary of each", "from the documents"]):
            for filename, chunks in docs.items():
                best_chunk = chunks[0] if chunks else "No relevant content"
                clean_chunk = best_chunk.replace("[PAGE", "").replace("]", "").strip()
                if len(clean_chunk) > 250:
                    clean_chunk = clean_chunk[:250] + "..."
                response_parts.append(f"📄 **{filename}**: {clean_chunk}")
        else:
            # Regular response - combine top results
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
        return {"valid": True, "message": f"Answer based on {doc_count} documents", "confidence": min(0.9, 0.6 + (doc_count * 0.1))}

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
            return {"percentage": 0, "label": "Very Low"}
        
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
        
        label = "High" if percentage > 70 else "Medium" if percentage > 40 else "Low"
        
        return {
            "percentage": percentage,
            "label": label,
            "source_count": source_count,
            "document_count": doc_count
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
        "documents": []  # Store document names
    }
    session_agents[session_id] = SearchAgent()
    return session_id

def get_session_agent(session_id):
    if session_id not in session_agents:
        session_agents[session_id] = SearchAgent()
    return session_agents[session_id]

# ========== API ==========

@app.get("/", response_class=HTMLResponse)
async def home():
    with open("app_enhanced.html", "r") as f:
        return f.read()

@app.get("/sessions")
async def get_sessions():
    sessions_list = []
    for sid, session in chat_sessions.items():
        doc_count = 0
        filenames = []
        if sid in session_agents:
            doc_count = session_agents[sid].get_document_count()
            filenames = session_agents[sid].get_filenames()
        
        sessions_list.append({
            "id": sid,
            "name": session.get("name", "Chat"),
            "created_at": session.get("created_at", datetime.now().isoformat()),
            "messages": session.get("messages", []),
            "documents": session.get("documents", []),
            "document_count": doc_count,
            "filenames": filenames
        })
    return {"sessions": sessions_list}

@app.post("/session/new")
async def new_session():
    session_id = create_session(f"Chat {len(chat_sessions)+1}")
    return {"session_id": session_id}

@app.get("/session/{session_id}")
async def get_session(session_id: str):
    session = chat_sessions.get(session_id)
    if not session:
        return {"error": "Session not found"}
    
    # Add filenames from agent
    if session_id in session_agents:
        session["filenames"] = session_agents[session_id].get_filenames()
        session["document_count"] = session_agents[session_id].get_document_count()
    
    return session

@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    if session_id in chat_sessions:
        del chat_sessions[session_id]
        if session_id in session_agents:
            del session_agents[session_id]
    return {"status": "deleted"}

@app.post("/ask")
async def ask_question(question: Question):
    session_id = question.session_id
    
    if not session_id or session_id not in chat_sessions:
        session_id = create_session("New Chat")
    
    agent = get_session_agent(session_id)
    
    if agent.get_document_count() == 0:
        return {"error": "No documents uploaded for this chat. Please upload a PDF first."}
    
    search_results, search_status = agent.search(question.question, top_k=20)
    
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
            "document_names": list(set(r.get('filename', 'Unknown') for r in search_results))
        }
    })
    
    return {
        "final_answer": final_answer,
        "confidence": confidence,
        "sources_found": len(search_results),
        "documents_found": doc_count,
        "document_names": list(set(r.get('filename', 'Unknown') for r in search_results)),
        "validation_valid": validation["valid"],
        "validation_message": validation["message"],
        "agent_count": agent_count,
        "agent_roles": agent_roles,
        "complexity": complexity,
        "anomalies": anomaly_result["anomalies"],
        "session_id": session_id
    }

@app.post("/upload-multiple")
async def upload_multiple_files(files: List[UploadFile] = File(...)):
    global search_agent_global
    
    processed = 0
    filenames = []
    
    for file in files:
        if file.filename.endswith('.pdf'):
            file_path = f"/app/data/{file.filename}"
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            processed += 1
            filenames.append(file.filename)
    
    if processed > 0:
        # Create a new search agent with all documents
        search_agent_global = SearchAgent()
        for filename in filenames:
            file_path = f"/app/data/{filename}"
            search_agent_global.process_document(file_path, filename)
        
        return {
            "status": "success", 
            "message": f"Processed {processed} documents", 
            "files_processed": processed,
            "filenames": filenames,
            "chunks_created": sum(1 for _ in search_agent_global.all_chunks)
        }
    return {"status": "error", "message": "No valid PDF files found"}

@app.post("/upload-to-session")
async def upload_to_session(
    files: List[UploadFile] = File(...),
    session_id: Optional[str] = None
):
    # If no session_id, create one
    if session_id is None or session_id not in chat_sessions:
        session_id = create_session("New Chat")
    
    agent = get_session_agent(session_id)
    processed = 0
    filenames = []
    
    for file in files:
        if file.filename.endswith('.pdf'):
            file_path = f"/app/data/{session_id}_{file.filename}"
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            
            result = agent.process_document(file_path, file.filename)
            if result["status"] == "success":
                processed += 1
                filenames.append(file.filename)
    
    if processed > 0:
        chat_sessions[session_id]["documents"] = filenames
        return {
            "status": "success", 
            "message": f"Processed {processed} documents", 
            "files_processed": processed,
            "filenames": filenames,
            "session_id": session_id
        }
    return {"status": "error", "message": "No valid PDF files found"}

@app.get("/status")
async def get_status():
    total_docs = 0
    for sid, agent in session_agents.items():
        total_docs += agent.get_document_count()
    
    return {
        "project": "Enclave", 
        "version": "2.0.0", 
        "status": "ready", 
        "sessions": len(chat_sessions), 
        "security": "100% offline",
        "total_documents": total_docs
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
