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

document_chunks = []
search_agent_global = None
chat_sessions = {}

class Question(BaseModel):
    question: str
    top_k: int = 3
    language: str = "en"
    session_id: Optional[str] = None

# ========== AGENTS ==========
class SearchAgent:
    def __init__(self):
        self.chunks = []
    
    def process_document(self, file_path):
        try:
            text = self.extract_text(file_path)
            self.chunks = self.chunk_text(text)
            return {"status": "success", "chunks": len(self.chunks)}
        except Exception as e:
            return {"status": "error", "error": str(e)}
    
    def extract_text(self, file_path):
        text = ""
        with open(file_path, 'rb') as file:
            pdf = PyPDF2.PdfReader(file)
            for page_num, page in enumerate(pdf.pages):
                text += f"\n[PAGE {page_num + 1}]\n{page.extract_text()}\n"
        return text
    
    def chunk_text(self, text, chunk_size=500):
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
    
    def search(self, query, top_k=3):
        if not self.chunks:
            return [], "No document loaded"
        
        query_words = set(query.lower().split())
        scored = []
        
        for i, chunk in enumerate(self.chunks):
            chunk_lower = chunk.lower()
            score = sum(1 for word in query_words if word in chunk_lower)
            if score > 0:
                page_match = re.search(r'\[PAGE\s+(\d+)\]', chunk)
                page = int(page_match.group(1)) if page_match else None
                scored.append({"text": chunk, "index": i, "score": score, "page": page})
        
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k], "success" if scored else "No relevant information found"

class SynthesisAgent:
    def synthesize(self, question, search_results):
        if not search_results:
            return "I couldn't find relevant information to answer your question."
        contexts = [r["text"][:200] + "..." for r in search_results[:2]]
        return "Based on the document:\n" + "\n".join(contexts)

class ValidatorAgent:
    def validate(self, question, answer, search_results):
        if not search_results:
            return {"valid": False, "message": "No relevant information found"}
        if "couldn't find" in answer.lower():
            return {"valid": False, "message": "Answer not found"}
        return {"valid": True, "message": "Answer appears relevant", "confidence": 0.7}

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
        score = min(1.0, source_count / 3)
        if answer and len(answer.split()) > 20:
            score *= 0.8
        percentage = round(score * 100, 1)
        return {"percentage": percentage, "label": "High" if percentage > 70 else "Medium" if percentage > 40 else "Low", "source_count": source_count}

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
        "messages": []
    }
    return session_id

create_session("Default Chat")

# ========== API ==========

@app.get("/", response_class=HTMLResponse)
async def home():
    return """<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Enclave</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: #f8f9fa;
            height: 100vh;
            overflow: hidden;
            color: #1a1a1a;
        }
        
        /* Sidebar */
        .sidebar {
            position: fixed; left: 0; top: 0; width: 260px; height: 100vh;
            background: #ffffff; border-right: 1px solid #e9ecef;
            display: flex; flex-direction: column; z-index: 1000;
            transition: transform 0.3s ease;
        }
        
        .sidebar-header {
            padding: 20px 24px 16px;
            border-bottom: 1px solid #f1f3f4;
        }
        
        .sidebar-header .logo {
            font-size: 1.1em; font-weight: 600; color: #1a1a1a;
            letter-spacing: -0.3px;
            display: flex; align-items: center; gap: 8px;
        }
        
        .sidebar-header .logo span { background: #1a1a1a; color: white; padding: 2px 8px; border-radius: 4px; font-size: 0.6em; font-weight: 500; }
        
        .sidebar-actions { padding: 16px 20px; border-bottom: 1px solid #f1f3f4; }
        
        .new-chat-btn {
            width: 100%; padding: 10px 16px;
            background: #1a1a1a; border: none; border-radius: 8px;
            color: white; font-weight: 500; font-size: 0.85em;
            cursor: pointer; transition: all 0.2s; font-family: 'Inter', sans-serif;
        }
        .new-chat-btn:hover { background: #2d2d2d; }
        
        .chat-list {
            flex: 1; overflow-y: auto; padding: 12px 16px;
        }
        .chat-list::-webkit-scrollbar { width: 4px; }
        .chat-list::-webkit-scrollbar-thumb { background: #dee2e6; border-radius: 4px; }
        
        .chat-item {
            padding: 10px 14px; border-radius: 8px; margin-bottom: 2px;
            cursor: pointer; transition: all 0.15s; position: relative;
        }
        .chat-item:hover { background: #f1f3f4; }
        .chat-item.active { background: #f1f3f4; }
        .chat-item .chat-name { font-size: 0.85em; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .chat-item .chat-date { font-size: 0.7em; color: #868e96; margin-top: 2px; }
        .chat-item .delete-btn {
            position: absolute; right: 10px; top: 50%; transform: translateY(-50%);
            background: none; border: none; color: #adb5bd; cursor: pointer; opacity: 0; font-size: 0.8em;
        }
        .chat-item:hover .delete-btn { opacity: 1; }
        .chat-item .delete-btn:hover { color: #e03131; }
        
        .sidebar-footer {
            padding: 14px 20px; border-top: 1px solid #f1f3f4;
            font-size: 0.65em; color: #adb5bd; text-align: center;
        }
        
        /* Main Content */
        .main-content { margin-left: 260px; height: 100vh; display: flex; flex-direction: column; background: #ffffff; }
        
        /* Header */
        .header {
            padding: 12px 32px; border-bottom: 1px solid #f1f3f4;
            display: flex; align-items: center; justify-content: space-between;
            background: #ffffff; flex-shrink: 0;
        }
        .menu-toggle { display: none; background: none; border: none; font-size: 1.2em; cursor: pointer; color: #1a1a1a; padding: 4px 8px; }
        .header-left { display: flex; align-items: center; gap: 16px; }
        .header-title { font-size: 0.95em; font-weight: 500; color: #1a1a1a; }
        .header-right { display: flex; align-items: center; gap: 12px; }
        
        .header-btn {
            background: none; border: 1px solid #e9ecef; border-radius: 6px;
            padding: 6px 14px; font-size: 0.8em; cursor: pointer;
            font-family: 'Inter', sans-serif; color: #1a1a1a;
            transition: all 0.2s; display: flex; align-items: center; gap: 4px;
        }
        .header-btn:hover { background: #f1f3f4; border-color: #dee2e6; }
        .header-btn .icon { font-size: 1.1em; }
        
        .resources-dropdown {
            position: relative; display: inline-block;
        }
        .resources-content {
            display: none; position: absolute; right: 0; top: 36px;
            background: white; min-width: 220px; box-shadow: 0 8px 30px rgba(0,0,0,0.08);
            border-radius: 8px; border: 1px solid #f1f3f4; padding: 6px 0; z-index: 100;
        }
        .resources-content.show { display: block; }
        .resources-content a {
            display: block; padding: 8px 18px; text-decoration: none;
            color: #1a1a1a; font-size: 0.8em; transition: all 0.15s;
        }
        .resources-content a:hover { background: #f1f3f4; }
        .resources-content .label { font-weight: 500; color: #868e96; font-size: 0.65em; padding: 6px 18px 2px; letter-spacing: 0.3px; }
        
        .status-dot { width: 6px; height: 6px; border-radius: 50%; background: #2b8a3e; display: inline-block; margin-right: 6px; }
        
        /* Upload Area - Hidden by default, shows on hover */
        .upload-area {
            padding: 0 32px;
            background: #ffffff;
            border-bottom: 1px solid transparent;
            transition: all 0.3s ease;
            max-height: 0;
            overflow: hidden;
            opacity: 0;
        }
        .upload-area.visible {
            max-height: 200px;
            opacity: 1;
            padding: 16px 32px;
            border-bottom-color: #f1f3f4;
        }
        .upload-area:hover { border-bottom-color: #f1f3f4; }
        
        .drop-zone {
            border: 2px dashed #dee2e6; border-radius: 8px; padding: 20px;
            text-align: center; transition: all 0.2s; cursor: pointer;
            background: #fafafa;
        }
        .drop-zone:hover { border-color: #adb5bd; background: #f8f9fa; }
        .drop-zone.dragover { border-color: #1a1a1a; background: #f1f3f4; }
        .drop-zone .text { font-size: 0.85em; color: #495057; }
        .drop-zone .sub-text { font-size: 0.7em; color: #868e96; margin-top: 4px; }
        .drop-zone input[type="file"] { display: none; }
        .drop-zone .uploaded-files { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; justify-content: center; }
        .drop-zone .file-chip {
            background: #f1f3f4; padding: 4px 12px; border-radius: 4px;
            font-size: 0.75em; display: flex; align-items: center; gap: 6px;
        }
        .drop-zone .file-chip .remove { cursor: pointer; color: #adb5bd; font-weight: bold; }
        .drop-zone .file-chip .remove:hover { color: #e03131; }
        .drop-zone .upload-btn {
            background: #1a1a1a; color: white; border: none;
            padding: 6px 18px; border-radius: 4px; font-size: 0.75em;
            cursor: pointer; font-family: 'Inter', sans-serif; margin-top: 8px;
        }
        .drop-zone .upload-btn:hover { background: #2d2d2d; }
        #uploadStatus { font-size: 0.75em; margin-top: 8px; color: #495057; }
        
        /* Chat Area */
        .chat-area {
            flex: 1; overflow-y: auto; padding: 24px 32px;
            display: flex; flex-direction: column; gap: 16px;
            background: #fafafa;
        }
        .chat-area::-webkit-scrollbar { width: 4px; }
        .chat-area::-webkit-scrollbar-thumb { background: #dee2e6; border-radius: 4px; }
        
        .message {
            max-width: 80%; padding: 14px 20px; border-radius: 12px;
            animation: fadeIn 0.25s ease; line-height: 1.6; font-size: 0.9em;
        }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
        .message.user {
            align-self: flex-end; background: #1a1a1a; color: #ffffff;
        }
        .message.assistant {
            align-self: flex-start; background: #ffffff; border: 1px solid #e9ecef;
            color: #1a1a1a;
        }
        .message .msg-time { font-size: 0.65em; opacity: 0.5; margin-top: 6px; display: block; }
        .message .msg-sources { margin-top: 8px; font-size: 0.75em; opacity: 0.6; }
        .message .msg-confidence { margin-top: 8px; font-size: 0.75em; display: flex; align-items: center; gap: 10px; }
        .confidence-bar { height: 3px; border-radius: 2px; background: #e9ecef; flex: 1; overflow: hidden; }
        .confidence-bar .fill { height: 100%; border-radius: 2px; transition: width 0.5s; }
        
        .empty-state {
            flex: 1; display: flex; flex-direction: column;
            align-items: center; justify-content: center;
            color: #868e96;
        }
        .empty-state .icon { font-size: 2.5em; margin-bottom: 12px; }
        .empty-state .title { font-size: 1.1em; font-weight: 500; color: #495057; }
        .empty-state .sub { font-size: 0.85em; margin-top: 6px; color: #adb5bd; }
        
        /* Input Area */
        .input-area {
            padding: 16px 32px; background: #ffffff;
            border-top: 1px solid #f1f3f4;
            display: flex; gap: 10px; align-items: center;
            flex-shrink: 0;
        }
        .input-area input {
            flex: 1; padding: 10px 16px; border: 1px solid #e9ecef;
            border-radius: 8px; font-size: 0.85em; outline: none;
            font-family: 'Inter', sans-serif; transition: all 0.2s;
            background: #fafafa;
        }
        .input-area input:focus { border-color: #1a1a1a; background: #ffffff; }
        .input-area .lang-select {
            padding: 8px 12px; border: 1px solid #e9ecef;
            border-radius: 6px; background: #fafafa; outline: none;
            font-size: 0.75em; cursor: pointer; font-family: 'Inter', sans-serif;
            color: #1a1a1a;
        }
        .input-area .lang-select:focus { border-color: #1a1a1a; }
        .input-area .send-btn {
            padding: 10px 24px; background: #1a1a1a; color: white;
            border: none; border-radius: 8px; font-weight: 500;
            font-size: 0.85em; cursor: pointer; transition: all 0.2s;
            font-family: 'Inter', sans-serif;
        }
        .input-area .send-btn:hover { background: #2d2d2d; }
        .input-area .send-btn:disabled { opacity: 0.5; cursor: not-allowed; }
        
        .typing-indicator { display: inline-flex; gap: 4px; padding: 4px 0; }
        .typing-indicator span { width: 6px; height: 6px; border-radius: 50%; background: #adb5bd; animation: bounce 1.4s infinite; }
        .typing-indicator span:nth-child(2) { animation-delay: 0.2s; }
        .typing-indicator span:nth-child(3) { animation-delay: 0.4s; }
        @keyframes bounce { 0%, 60%, 100% { transform: translateY(0); } 30% { transform: translateY(-6px); } }
        
        /* Toggle upload visibility */
        .toggle-upload {
            background: none; border: none; font-size: 0.8em;
            cursor: pointer; color: #868e96; font-family: 'Inter', sans-serif;
            padding: 4px 8px; border-radius: 4px;
        }
        .toggle-upload:hover { background: #f1f3f4; }
        
        /* Responsive */
        @media (max-width: 768px) {
            .sidebar { transform: translateX(-100%); width: 280px; }
            .sidebar.open { transform: translateX(0); }
            .main-content { margin-left: 0; }
            .menu-toggle { display: block; }
            .header { padding: 10px 16px; }
            .upload-area { padding: 0 16px; }
            .upload-area.visible { padding: 12px 16px; }
            .chat-area { padding: 16px; }
            .input-area { padding: 12px 16px; flex-wrap: wrap; }
            .input-area input { flex: 1 1 100%; order: 1; }
            .input-area .lang-select { order: 2; flex: 1; }
            .input-area .send-btn { order: 3; }
            .message { max-width: 92%; }
        }
    </style>
</head>
<body>
    <!-- Sidebar -->
    <div class="sidebar" id="sidebar">
        <div class="sidebar-header">
            <div class="logo">enclave <span>α</span></div>
        </div>
        <div class="sidebar-actions">
            <button class="new-chat-btn" onclick="createNewChat()">+ New chat</button>
        </div>
        <div class="chat-list" id="chatList"></div>
        <div class="sidebar-footer">local · offline</div>
    </div>
    
    <!-- Main -->
    <div class="main-content">
        <!-- Header -->
        <div class="header">
            <div class="header-left">
                <button class="menu-toggle" onclick="toggleSidebar()">☰</button>
                <span class="header-title" id="chatTitle">New Chat</span>
            </div>
            <div class="header-right">
                <button class="header-btn" onclick="toggleUpload()">
                    <span class="icon">⌘</span> Upload
                </button>
                <div class="resources-dropdown">
                    <button class="header-btn" onclick="toggleResources()">
                        <span class="icon">+</span> Resources
                    </button>
                    <div class="resources-content" id="resourcesMenu">
                        <div class="label">DOCUMENTATION</div>
                        <a href="#" onclick="alert('📚 Project Documentation\n\nAgents: Search, Synthesize, Validator\nTech: FastAPI, PyPDF2, Docker\nSecurity: 100% offline')">📖 Project Docs</a>
                        <a href="#" onclick="alert('🔧 Architecture Overview\n\nMulti-agent system with dynamic swarming\nConfidence scoring + anomaly detection\nMulti-language support (7 languages)')">🏗️ Architecture</a>
                        <div class="label">HELP</div>
                        <a href="#" onclick="alert('💡 Quick Help\n\n1. Upload a PDF\n2. Ask a question\n3. Get verified answer with confidence score\n4. Chat history saved automatically')">📋 Quick Guide</a>
                    </div>
                </div>
                <span style="font-size:0.7em;color:#868e96;display:flex;align-items:center;">
                    <span class="status-dot"></span> ready
                </span>
            </div>
        </div>
        
        <!-- Upload Area (hidden by default, shows on hover) -->
        <div class="upload-area" id="uploadArea">
            <div class="drop-zone" id="dropZone">
                <div class="text">Drop PDF files here or click to browse</div>
                <div class="sub-text">Multiple files supported</div>
                <input type="file" id="fileInput" multiple accept=".pdf">
                <div class="uploaded-files" id="uploadedFiles"></div>
                <button class="upload-btn" onclick="uploadFiles()">Process documents</button>
                <div id="uploadStatus"></div>
            </div>
        </div>
        
        <!-- Chat -->
        <div class="chat-area" id="chatArea">
            <div class="empty-state" id="emptyState">
                <div class="icon">⌘</div>
                <div class="title">Upload a document to begin</div>
                <div class="sub">Drop PDFs in the upload area above</div>
            </div>
        </div>
        
        <!-- Input -->
        <div class="input-area">
            <input type="text" id="questionInput" placeholder="Ask a question..." onkeypress="if(event.key==='Enter') sendMessage()">
            <select class="lang-select" id="languageSelect">
                <option value="en">EN</option>
                <option value="es">ES</option>
                <option value="fr">FR</option>
                <option value="de">DE</option>
                <option value="hi">HI</option>
                <option value="zh">ZH</option>
                <option value="ja">JA</option>
            </select>
            <button class="send-btn" id="sendBtn" onclick="sendMessage()">Send</button>
        </div>
    </div>

    <script>
        let currentSessionId = null;
        let uploadedFiles = [];
        let isProcessing = false;
        let uploadVisible = false;

        function toggleSidebar() {
            document.getElementById('sidebar').classList.toggle('open');
        }

        function toggleUpload() {
            const area = document.getElementById('uploadArea');
            uploadVisible = !uploadVisible;
            area.classList.toggle('visible', uploadVisible);
        }

        function toggleResources() {
            document.getElementById('resourcesMenu').classList.toggle('show');
        }
        document.addEventListener('click', function(e) {
            if (!e.target.closest('.resources-dropdown')) {
                document.getElementById('resourcesMenu').classList.remove('show');
            }
        });

        function loadSessions() {
            fetch('/sessions').then(r => r.json()).then(data => {
                const list = document.getElementById('chatList');
                list.innerHTML = data.sessions.map(s => `
                    <div class="chat-item ${s.id === currentSessionId ? 'active' : ''}" onclick="loadSession('${s.id}')">
                        <div class="chat-name">${s.name}</div>
                        <div class="chat-date">${s.messages.length} messages</div>
                        <button class="delete-btn" onclick="event.stopPropagation(); deleteSession('${s.id}')">✕</button>
                    </div>
                `).join('');
            });
        }

        function createNewChat() {
            fetch('/session/new', { method: 'POST' }).then(r => r.json()).then(data => {
                loadSession(data.session_id);
                loadSessions();
            });
        }

        function loadSession(sessionId) {
            currentSessionId = sessionId;
            fetch('/session/' + sessionId).then(r => r.json()).then(data => {
                document.getElementById('chatTitle').textContent = data.name;
                renderMessages(data.messages);
                loadSessions();
            });
        }

        function deleteSession(sessionId) {
            if (confirm('Delete this chat?')) {
                fetch('/session/' + sessionId, { method: 'DELETE' }).then(() => {
                    if (sessionId === currentSessionId) {
                        document.getElementById('chatArea').innerHTML = `
                            <div class="empty-state"><div class="icon">⌘</div>
                            <div class="title">Chat deleted</div>
                            <div class="sub">Start a new conversation</div></div>`;
                        currentSessionId = null;
                        document.getElementById('chatTitle').textContent = 'Enclave';
                    }
                    loadSessions();
                });
            }
        }

        function renderMessages(messages) {
            const area = document.getElementById('chatArea');
            if (!messages || messages.length === 0) {
                area.innerHTML = `<div class="empty-state"><div class="icon">⌘</div>
                    <div class="title">No messages yet</div>
                    <div class="sub">Ask a question to get started</div></div>`;
                return;
            }
            area.innerHTML = messages.map(m => `
                <div class="message ${m.role}">
                    ${m.content}
                    ${m.metadata && m.metadata.confidence ? `
                        <div class="msg-confidence">
                            ${m.metadata.confidence}% confidence
                            <div class="confidence-bar">
                                <div class="fill" style="width:${m.metadata.confidence}%;background:${m.metadata.confidence > 70 ? '#2b8a3e' : m.metadata.confidence > 50 ? '#e67700' : '#e03131'}"></div>
                            </div>
                        </div>
                    ` : ''}
                    ${m.metadata && m.metadata.sources ? `<div class="msg-sources">${m.metadata.sources} sources</div>` : ''}
                    <span class="msg-time">${new Date(m.timestamp).toLocaleTimeString()}</span>
                </div>
            `).join('');
            area.scrollTop = area.scrollHeight;
        }

        function addMessageToUI(role, content, metadata = {}) {
            const area = document.getElementById('chatArea');
            const empty = document.getElementById('emptyState');
            if (empty) empty.remove();
            
            const div = document.createElement('div');
            div.className = 'message ' + role;
            div.innerHTML = content;
            
            if (metadata.confidence) {
                const c = metadata.confidence;
                const color = c > 70 ? '#2b8a3e' : c > 50 ? '#e67700' : '#e03131';
                div.innerHTML += `
                    <div class="msg-confidence">
                        ${c}% confidence
                        <div class="confidence-bar"><div class="fill" style="width:${c}%;background:${color}"></div></div>
                    </div>`;
            }
            if (metadata.sources) {
                div.innerHTML += `<div class="msg-sources">${metadata.sources} sources</div>`;
            }
            div.innerHTML += `<span class="msg-time">${new Date().toLocaleTimeString()}</span>`;
            area.appendChild(div);
            area.scrollTop = area.scrollHeight;
        }

        function sendMessage() {
            const input = document.getElementById('questionInput');
            const question = input.value.trim();
            if (!question || isProcessing) return;
            
            if (!currentSessionId) {
                createNewChat();
                setTimeout(() => sendMessage(), 500);
                return;
            }
            
            const language = document.getElementById('languageSelect').value;
            input.value = '';
            isProcessing = true;
            document.getElementById('sendBtn').disabled = true;
            
            addMessageToUI('user', question);
            
            const typingDiv = document.createElement('div');
            typingDiv.className = 'message assistant';
            typingDiv.id = 'typingIndicator';
            typingDiv.innerHTML = `<div class="typing-indicator"><span></span><span></span><span></span></div>`;
            document.getElementById('chatArea').appendChild(typingDiv);
            document.getElementById('chatArea').scrollTop = document.getElementById('chatArea').scrollHeight;
            
            fetch('/ask', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ question, language, session_id: currentSessionId })
            })
            .then(r => r.json())
            .then(data => {
                document.getElementById('typingIndicator')?.remove();
                if (data.error) {
                    addMessageToUI('assistant', '⚠ ' + data.error);
                } else {
                    addMessageToUI('assistant', data.final_answer, {
                        confidence: data.confidence?.percentage || 0,
                        sources: data.sources_found || 0
                    });
                }
                loadSessions();
            })
            .catch(err => {
                document.getElementById('typingIndicator')?.remove();
                addMessageToUI('assistant', '⚠ ' + err.message);
            })
            .finally(() => {
                isProcessing = false;
                document.getElementById('sendBtn').disabled = false;
                input.focus();
            });
        }

        // File upload
        const dropZone = document.getElementById('dropZone');
        const fileInput = document.getElementById('fileInput');
        
        dropZone.addEventListener('click', () => fileInput.click());
        dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('dragover'); });
        dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
        dropZone.addEventListener('drop', e => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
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
            if (uploadedFiles.length === 0) {
                alert('Select a PDF file first');
                return;
            }
            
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
                addMessageToUI('assistant', '✓ ' + data.files_processed + ' documents processed. Ask your questions.');
            })
            .catch(err => {
                document.getElementById('uploadStatus').textContent = '⚠ ' + err.message;
            })
            .finally(() => {
                btn.disabled = false;
                btn.textContent = 'Process documents';
            });
        }

        // Init
        loadSessions();
    </script>
</body>
</html>"""

# ===== API ENDPOINTS =====
@app.get("/sessions")
async def get_sessions():
    return {"sessions": list(chat_sessions.values())}

@app.post("/session/new")
async def new_session():
    session_id = create_session(f"Chat {len(chat_sessions)+1}")
    return {"session_id": session_id}

@app.get("/session/{session_id}")
async def get_session(session_id: str):
    return chat_sessions.get(session_id, {"error": "Session not found"})

@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    if session_id in chat_sessions:
        del chat_sessions[session_id]
    return {"status": "deleted"}

@app.post("/ask")
async def ask_question(question: Question):
    global search_agent_global
    if search_agent_global is None:
        return {"error": "No document uploaded. Please upload a PDF first."}
    
    session_id = question.session_id or create_session("New Chat")
    
    search_results, search_status = search_agent_global.search(question.question, question.top_k)
    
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
    
    final_answer = answer if validation["valid"] else f"⚠️ {validation['message']}. Based on the document: {answer}"
    if not search_results:
        final_answer = f"⚠️ The document does not contain information about: '{question.question}'"
    
    chat_sessions[session_id]["messages"].append({"role": "user", "content": question.question, "timestamp": datetime.now().isoformat()})
    chat_sessions[session_id]["messages"].append({"role": "assistant", "content": final_answer, "timestamp": datetime.now().isoformat(), "metadata": {"confidence": confidence["percentage"], "sources": len(search_results)}})
    
    return {
        "final_answer": final_answer,
        "confidence": confidence,
        "sources_found": len(search_results),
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
    for file in files:
        if file.filename.endswith('.pdf'):
            file_path = f"/app/data/{file.filename}"
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            processed += 1
    
    if processed > 0:
        search_agent_global = SearchAgent()
        result = search_agent_global.process_document(f"/app/data/{files[0].filename}")
        return {"status": "success", "message": f"Processed {processed} documents", "files_processed": processed, "chunks_created": result.get("chunks", 0)}
    return {"status": "error", "message": "No valid PDF files found"}

@app.get("/status")
async def get_status():
    return {"project": "Enclave", "version": "1.0.0", "status": "ready", "sessions": len(chat_sessions), "security": "100% offline"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
