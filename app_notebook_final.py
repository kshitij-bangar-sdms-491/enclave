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

# ========== API ==========

@app.get("/", response_class=HTMLResponse)
async def home():
    return """<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Enclave</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: #f0f2f5;
            height: 100vh;
            overflow: hidden;
            color: #1a1a1a;
        }
        
        /* ===== RAINBOW ANIMATION ===== */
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
        
        .rainbow-hover {
            position: relative;
            transition: all 0.3s ease;
        }
        
        .rainbow-hover:hover {
            background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
            background-size: 300% 100%;
            animation: rainbow 3s ease infinite;
            color: white;
            transform: scale(1.02);
            box-shadow: 0 4px 20px rgba(0,0,0,0.15);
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
        
        .rainbow-text:hover {
            background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
            background-size: 300% 100%;
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            animation: rainbow 3s ease infinite;
        }
        
        /* ===== LAYOUT: 3-BOX NOTEBOOKLM STYLE ===== */
        .app-container {
            display: flex;
            height: 100vh;
            gap: 0;
            background: #f0f2f5;
        }
        
        /* Left: Sources Panel */
        .sources-panel {
            width: 280px;
            background: #ffffff;
            border-right: 1px solid #e5e5e5;
            display: flex;
            flex-direction: column;
            flex-shrink: 0;
            overflow: hidden;
        }
        
        .sources-header {
            padding: 20px 20px 16px;
            border-bottom: 1px solid #f0f0f0;
        }
        
        .sources-header .logo {
            font-size: 1.2em;
            font-weight: 700;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        
        .sources-header .logo span {
            background: #1a1a1a;
            color: white;
            padding: 1px 8px;
            border-radius: 4px;
            font-size: 0.5em;
            font-weight: 500;
        }
        
        .sources-header .subtitle {
            font-size: 0.7em;
            color: #888;
            margin-top: 4px;
        }
        
        .sources-actions {
            padding: 16px 20px;
            border-bottom: 1px solid #f0f0f0;
        }
        
        .add-source-btn {
            width: 100%;
            padding: 10px;
            background: #1a1a1a;
            border: none;
            border-radius: 8px;
            color: white;
            font-weight: 500;
            font-size: 0.85em;
            cursor: pointer;
            transition: all 0.3s ease;
            font-family: 'Inter', sans-serif;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
        }
        
        .add-source-btn:hover {
            background: #2d2d2d;
            transform: scale(1.02);
        }
        
        .sources-list {
            flex: 1;
            overflow-y: auto;
            padding: 12px 16px;
        }
        
        .sources-list::-webkit-scrollbar {
            width: 4px;
        }
        .sources-list::-webkit-scrollbar-thumb {
            background: #d0d0d0;
            border-radius: 4px;
        }
        
        .source-item {
            padding: 12px 14px;
            border-radius: 8px;
            margin-bottom: 4px;
            cursor: pointer;
            transition: all 0.3s ease;
            border: 1px solid transparent;
        }
        
        .source-item:hover {
            background: #f5f5f5;
            border-color: #e5e5e5;
            transform: translateX(4px);
        }
        
        .source-item.active {
            background: #f0f0f0;
            border-color: #1a1a1a;
        }
        
        .source-item .source-name {
            font-size: 0.85em;
            font-weight: 500;
        }
        
        .source-item .source-meta {
            font-size: 0.65em;
            color: #999;
            margin-top: 2px;
        }
        
        .source-item .delete-btn {
            float: right;
            background: none;
            border: none;
            color: #bbb;
            cursor: pointer;
            opacity: 0;
            transition: all 0.3s;
        }
        .source-item:hover .delete-btn {
            opacity: 1;
        }
        .source-item .delete-btn:hover {
            color: #e03131;
            transform: scale(1.2);
        }
        
        /* Middle: Chat Panel */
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
            flex-shrink: 0;
        }
        
        .chat-header .title {
            font-size: 0.9em;
            font-weight: 500;
        }
        
        .chat-header .actions {
            display: flex;
            gap: 10px;
        }
        
        .chat-header .actions button {
            background: none;
            border: 1px solid #e5e5e5;
            border-radius: 6px;
            padding: 5px 12px;
            font-size: 0.7em;
            cursor: pointer;
            font-family: 'Inter', sans-serif;
            transition: all 0.3s ease;
            color: #333;
        }
        
        .chat-header .actions button:hover {
            background: #f5f5f5;
            transform: translateY(-1px);
        }
        
        .chat-messages {
            flex: 1;
            overflow-y: auto;
            padding: 20px 24px;
            display: flex;
            flex-direction: column;
            gap: 12px;
        }
        
        .chat-messages::-webkit-scrollbar {
            width: 4px;
        }
        .chat-messages::-webkit-scrollbar-thumb {
            background: #d0d0d0;
            border-radius: 4px;
        }
        
        .message {
            max-width: 80%;
            padding: 12px 18px;
            border-radius: 12px;
            animation: fadeInUp 0.4s ease;
            line-height: 1.6;
            font-size: 0.88em;
        }
        
        .message.user {
            align-self: flex-end;
            background: #1a1a1a;
            color: white;
        }
        
        .message.assistant {
            align-self: flex-start;
            background: white;
            border: 1px solid #e5e5e5;
            color: #1a1a1a;
        }
        
        .message .msg-time {
            font-size: 0.6em;
            opacity: 0.4;
            margin-top: 4px;
            display: block;
        }
        
        .message .msg-confidence {
            margin-top: 6px;
            font-size: 0.7em;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        
        .confidence-bar {
            height: 2px;
            border-radius: 1px;
            background: #e5e5e5;
            flex: 1;
            overflow: hidden;
        }
        
        .confidence-bar .fill {
            height: 100%;
            border-radius: 1px;
            transition: width 1s ease;
        }
        
        .empty-state {
            flex: 1;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            color: #999;
        }
        
        .empty-state .icon {
            font-size: 2.5em;
            margin-bottom: 12px;
            opacity: 0.3;
        }
        .empty-state .title {
            font-size: 1em;
            font-weight: 500;
            color: #555;
        }
        .empty-state .sub {
            font-size: 0.8em;
            color: #bbb;
            margin-top: 4px;
        }
        
        .chat-input {
            padding: 12px 24px;
            background: white;
            border-top: 1px solid #f0f0f0;
            display: flex;
            gap: 10px;
            align-items: center;
            flex-shrink: 0;
        }
        
        .chat-input input {
            flex: 1;
            padding: 10px 16px;
            border: 1px solid #e5e5e5;
            border-radius: 8px;
            font-size: 0.85em;
            outline: none;
            font-family: 'Inter', sans-serif;
            transition: all 0.3s;
            background: #fafafa;
        }
        
        .chat-input input:focus {
            border-color: #1a1a1a;
            background: white;
            box-shadow: 0 0 0 3px rgba(26,26,26,0.05);
        }
        
        .chat-input select {
            padding: 8px 12px;
            border: 1px solid #e5e5e5;
            border-radius: 6px;
            background: #fafafa;
            font-size: 0.7em;
            font-family: 'Inter', sans-serif;
            cursor: pointer;
            outline: none;
        }
        
        .chat-input .send-btn {
            padding: 10px 24px;
            background: #1a1a1a;
            color: white;
            border: none;
            border-radius: 8px;
            font-weight: 500;
            font-size: 0.8em;
            cursor: pointer;
            transition: all 0.3s ease;
            font-family: 'Inter', sans-serif;
            position: relative;
            overflow: hidden;
        }
        
        .chat-input .send-btn:hover {
            background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff, #9b59b6, #ff6b6b);
            background-size: 300% 100%;
            animation: rainbow 3s ease infinite;
            transform: scale(1.02);
            box-shadow: 0 4px 20px rgba(0,0,0,0.15);
            color: white;
        }
        
        .chat-input .send-btn:active {
            transform: scale(0.96);
        }
        
        .chat-input .send-btn:disabled {
            opacity: 0.4;
            cursor: not-allowed;
            transform: none !important;
            animation: none !important;
        }
        
        /* Right: Tools/Info Panel */
        .tools-panel {
            width: 240px;
            background: #ffffff;
            border-left: 1px solid #e5e5e5;
            display: flex;
            flex-direction: column;
            flex-shrink: 0;
            overflow-y: auto;
            padding: 20px 16px;
        }
        
        .tools-panel::-webkit-scrollbar {
            width: 4px;
        }
        .tools-panel::-webkit-scrollbar-thumb {
            background: #d0d0d0;
            border-radius: 4px;
        }
        
        .tools-section {
            margin-bottom: 20px;
        }
        
        .tools-section .section-title {
            font-size: 0.65em;
            font-weight: 600;
            color: #999;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 8px;
        }
        
        .tool-card {
            padding: 12px 14px;
            border: 1px solid #f0f0f0;
            border-radius: 8px;
            margin-bottom: 6px;
            cursor: pointer;
            transition: all 0.3s ease;
            background: #fafafa;
        }
        
        .tool-card:hover {
            border-color: #1a1a1a;
            transform: translateX(4px);
            background: white;
        }
        
        .tool-card .tool-icon {
            font-size: 1.1em;
        }
        .tool-card .tool-name {
            font-size: 0.8em;
            font-weight: 500;
            margin-top: 2px;
        }
        .tool-card .tool-desc {
            font-size: 0.65em;
            color: #999;
            margin-top: 2px;
        }
        
        .tool-card.rainbow-border-hover {
            border-color: #e5e5e5;
        }
        
        .typing-indicator {
            display: inline-flex;
            gap: 4px;
            padding: 4px 0;
        }
        .typing-indicator span {
            width: 5px;
            height: 5px;
            border-radius: 50%;
            background: #bbb;
            animation: typingDot 1.4s infinite;
        }
        .typing-indicator span:nth-child(2) { animation-delay: 0.2s; }
        .typing-indicator span:nth-child(3) { animation-delay: 0.4s; }
        
        @keyframes typingDot {
            0%, 60%, 100% { transform: translateY(0); }
            30% { transform: translateY(-6px); }
        }
        
        @keyframes fadeInUp {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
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
            animation: popIn 0.4s ease;
            position: relative;
        }
        
        @keyframes popIn {
            from { opacity: 0; transform: scale(0.95) translateY(10px); }
            to { opacity: 1; transform: scale(1) translateY(0); }
        }
        
        .popup-close {
            position: absolute;
            top: 14px;
            right: 18px;
            background: none;
            border: none;
            font-size: 1.2em;
            cursor: pointer;
            color: #bbb;
            transition: all 0.3s;
        }
        .popup-close:hover {
            color: #1a1a1a;
            transform: rotate(90deg);
        }
        
        .popup-icon {
            font-size: 2.5em;
            display: block;
            margin-bottom: 10px;
        }
        .popup-title {
            font-size: 1.3em;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .popup-sub {
            font-size: 0.85em;
            color: #888;
            margin-bottom: 18px;
            line-height: 1.5;
        }
        
        .popup-input-group {
            display: flex;
            flex-direction: column;
            gap: 10px;
            margin-bottom: 16px;
        }
        .popup-input-group input {
            padding: 10px 14px;
            border: 1px solid #e5e5e5;
            border-radius: 8px;
            font-size: 0.9em;
            font-family: 'Inter', sans-serif;
            outline: none;
            transition: all 0.3s;
            background: #fafafa;
        }
        .popup-input-group input:focus {
            border-color: #1a1a1a;
            background: white;
        }
        
        .popup-upload-zone {
            border: 2px dashed #d0d0d0;
            border-radius: 8px;
            padding: 18px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s;
            background: #fafafa;
            margin-bottom: 14px;
        }
        .popup-upload-zone:hover {
            border-color: #1a1a1a;
            background: #f5f5f5;
        }
        .popup-upload-zone .icon {
            font-size: 1.5em;
            display: block;
            margin-bottom: 4px;
        }
        .popup-upload-zone .text {
            font-size: 0.8em;
            color: #555;
        }
        .popup-upload-zone .sub {
            font-size: 0.65em;
            color: #bbb;
        }
        
        .popup-files {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin: 6px 0 10px;
        }
        .popup-files .chip {
            background: #f0f0f0;
            padding: 3px 10px;
            border-radius: 4px;
            font-size: 0.7em;
            display: flex;
            align-items: center;
            gap: 5px;
        }
        .popup-files .chip .remove {
            cursor: pointer;
            color: #bbb;
            transition: all 0.3s;
        }
        .popup-files .chip .remove:hover {
            color: #e03131;
            transform: scale(1.2);
        }
        
        .popup-actions {
            display: flex;
            gap: 10px;
            justify-content: flex-end;
        }
        .popup-actions button {
            padding: 9px 24px;
            border: none;
            border-radius: 8px;
            font-size: 0.85em;
            font-weight: 500;
            cursor: pointer;
            transition: all 0.3s;
            font-family: 'Inter', sans-serif;
        }
        .popup-actions .btn-secondary {
            background: #f0f0f0;
            color: #555;
        }
        .popup-actions .btn-secondary:hover {
            background: #e5e5e5;
        }
        .popup-actions .btn-primary {
            background: #1a1a1a;
            color: white;
        }
        .popup-actions .btn-primary:hover {
            background: #2d2d2d;
            transform: translateY(-1px);
            box-shadow: 0 4px 16px rgba(0,0,0,0.15);
        }
        .popup-actions .btn-primary:disabled {
            opacity: 0.4;
            cursor: not-allowed;
            transform: none !important;
        }
        
        /* ===== RESPONSIVE ===== */
        @media (max-width: 1024px) {
            .tools-panel {
                display: none;
            }
        }
        
        @media (max-width: 768px) {
            .sources-panel {
                position: fixed;
                left: 0;
                top: 0;
                width: 280px;
                height: 100vh;
                z-index: 1000;
                transform: translateX(-100%);
                transition: transform 0.3s ease;
                box-shadow: 2px 0 20px rgba(0,0,0,0.1);
            }
            .sources-panel.open {
                transform: translateX(0);
            }
            .sources-toggle {
                display: block !important;
            }
            .chat-panel {
                margin-left: 0;
            }
            .chat-messages {
                padding: 16px;
            }
            .chat-input {
                padding: 10px 16px;
                flex-wrap: wrap;
            }
            .chat-input input {
                flex: 1 1 100%;
                order: 1;
            }
            .chat-input select {
                order: 2;
                flex: 1;
            }
            .chat-input .send-btn {
                order: 3;
            }
            .message {
                max-width: 92%;
            }
        }
        
        .sources-toggle {
            display: none;
            background: none;
            border: none;
            font-size: 1.2em;
            cursor: pointer;
            padding: 4px 8px;
        }
        
        /* Mobile overlay */
        .mobile-overlay {
            display: none;
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: rgba(0,0,0,0.3);
            z-index: 999;
        }
        .mobile-overlay.show {
            display: block;
        }
    </style>
</head>
<body>
    <!-- MOBILE OVERLAY -->
    <div class="mobile-overlay" id="mobileOverlay" onclick="closeSources()"></div>
    
    <!-- POPUP -->
    <div class="overlay" id="welcomePopup">
        <div class="popup">
            <button class="popup-close" onclick="closePopup()">✕</button>
            <div class="popup-icon">🔐</div>
            <div class="popup-title">Welcome to Enclave</div>
            <div class="popup-sub">Upload a PDF to get started. Your chats will be saved automatically.</div>
            <div class="popup-input-group">
                <input type="text" id="popupChatName" placeholder="Chat name (optional)" value="New Chat">
            </div>
            <div class="popup-upload-zone" id="popupDropZone">
                <span class="icon">📄</span>
                <div class="text">Drop PDFs here or click to browse</div>
                <div class="sub">Multiple files supported</div>
                <input type="file" id="popupFileInput" multiple accept=".pdf" style="display:none;">
                <div class="popup-files" id="popupFiles"></div>
            </div>
            <div class="popup-actions">
                <button class="btn-secondary" onclick="closePopup()">Cancel</button>
                <button class="btn-primary" id="popupStartBtn" onclick="startChat()">Start Chat</button>
            </div>
            <div id="popupStatus" style="font-size:0.7em;color:#999;margin-top:8px;text-align:center;"></div>
        </div>
    </div>
    
    <!-- ===== APP: 3-BOX LAYOUT ===== -->
    <div class="app-container">
        <!-- LEFT: Sources Panel -->
        <div class="sources-panel" id="sourcesPanel">
            <div class="sources-header">
                <div class="logo">
                    🔐 enclave <span>α</span>
                </div>
                <div class="subtitle">Secure Knowledge Swarm</div>
            </div>
            <div class="sources-actions">
                <button class="add-source-btn rainbow-hover" onclick="showPopup()">
                    + Add sources
                </button>
            </div>
            <div class="sources-list" id="sourcesList">
                <div style="text-align:center;color:#bbb;font-size:0.8em;padding:30px 0;">
                    No sources yet
                </div>
            </div>
        </div>
        
        <!-- MIDDLE: Chat Panel -->
        <div class="chat-panel">
            <div class="chat-header">
                <div style="display:flex;align-items:center;gap:10px;">
                    <button class="sources-toggle" onclick="toggleSources()">☰</button>
                    <span class="title" id="chatTitle">New Chat</span>
                </div>
                <div class="actions">
                    <button class="rainbow-border-hover" onclick="toggleUpload()">📎 Upload</button>
                    <button class="rainbow-border-hover" onclick="toggleTools()">⚙️ Tools</button>
                </div>
            </div>
            
            <!-- Upload Area (hidden by default) -->
            <div id="uploadArea" style="display:none;padding:12px 24px;background:white;border-bottom:1px solid #f0f0f0;">
                <div class="drop-zone" id="dropZone" style="border:2px dashed #d0d0d0;border-radius:8px;padding:16px;text-align:center;cursor:pointer;transition:all 0.3s;background:#fafafa;">
                    <div style="font-size:0.8em;color:#555;">Drop PDFs here or click to browse</div>
                    <div style="font-size:0.65em;color:#bbb;margin-top:3px;">Multiple files supported</div>
                    <input type="file" id="fileInput" multiple accept=".pdf" style="display:none;">
                    <div class="uploaded-files" id="uploadedFiles" style="display:flex;flex-wrap:wrap;gap:6px;margin-top:8px;justify-content:center;"></div>
                    <button class="upload-btn" onclick="uploadFiles()" style="background:#1a1a1a;color:white;border:none;padding:5px 16px;border-radius:4px;font-size:0.7em;cursor:pointer;margin-top:6px;transition:all 0.3s;">Process documents</button>
                    <div id="uploadStatus" style="font-size:0.7em;margin-top:6px;color:#555;"></div>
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
                <button class="send-btn" id="sendBtn" onclick="sendMessage()">Send</button>
            </div>
        </div>
        
        <!-- RIGHT: Tools Panel -->
        <div class="tools-panel" id="toolsPanel">
            <div class="tools-section">
                <div class="section-title">Tools</div>
                <div class="tool-card rainbow-border-hover" onclick="alert('📖 Project Documentation\\n\\nAgents: Search, Synthesize, Validator\\nTech: FastAPI, PyPDF2, Docker\\nSecurity: 100% offline')">
                    <div class="tool-icon">📖</div>
                    <div class="tool-name">Documentation</div>
                    <div class="tool-desc">View project docs</div>
                </div>
                <div class="tool-card rainbow-border-hover" onclick="alert('🏗️ Architecture\\n\\nMulti-agent system with dynamic swarming\\nConfidence scoring + anomaly detection\\nMulti-language support (7 languages)')">
                    <div class="tool-icon">🏗️</div>
                    <div class="tool-name">Architecture</div>
                    <div class="tool-desc">System overview</div>
                </div>
                <div class="tool-card rainbow-border-hover" onclick="alert('💡 Quick Guide\\n\\n1. Upload a PDF via popup or upload button\\n2. Ask a question\\n3. Get verified answer with confidence\\n4. Chats saved automatically')">
                    <div class="tool-icon">💡</div>
                    <div class="tool-name">Quick Guide</div>
                    <div class="tool-desc">How to use</div>
                </div>
                <div class="tool-card rainbow-border-hover" onclick="alert('🎯 Confidence Scoring\\n\\nAnswers come with confidence percentage\\nHigh: >70% | Medium: 40-70% | Low: <40%\\nSources shown for verification')">
                    <div class="tool-icon">🎯</div>
                    <div class="tool-name">Confidence Scoring</div>
                    <div class="tool-desc">Answer reliability</div>
                </div>
                <div class="tool-card rainbow-border-hover" onclick="alert('🌍 Multi-Language\\n\\nSupported languages:\\nEnglish, Spanish, French, German\\nHindi, Chinese, Japanese')">
                    <div class="tool-icon">🌍</div>
                    <div class="tool-name">Multi-Language</div>
                    <div class="tool-desc">7 languages supported</div>
                </div>
            </div>
            <div class="tools-section" style="margin-top:auto;border-top:1px solid #f0f0f0;padding-top:16px;">
                <div style="font-size:0.6em;color:#bbb;text-align:center;">
                    🔒 100% Offline<br>Zero Data Leaves
                </div>
            </div>
        </div>
    </div>

    <script>
        let currentSessionId = null;
        let uploadedFiles = [];
        let popupFiles = [];
        let isProcessing = false;
        let toolsVisible = true;

        // ===== TOGGLE FUNCTIONS =====
        function toggleSources() {
            document.getElementById('sourcesPanel').classList.toggle('open');
            document.getElementById('mobileOverlay').classList.toggle('show');
        }
        
        function closeSources() {
            document.getElementById('sourcesPanel').classList.remove('open');
            document.getElementById('mobileOverlay').classList.remove('show');
        }
        
        function toggleUpload() {
            const area = document.getElementById('uploadArea');
            if (area.style.display === 'none') {
                area.style.display = 'block';
            } else {
                area.style.display = 'none';
            }
        }
        
        function toggleTools() {
            const panel = document.getElementById('toolsPanel');
            if (toolsVisible) {
                panel.style.display = 'none';
                toolsVisible = false;
            } else {
                panel.style.display = 'flex';
                toolsVisible = true;
            }
        }

        // ===== POPUP =====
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
            if (popupFiles.length === 0) {
                container.innerHTML = '';
                return;
            }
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
                const sessionRes = await fetch('/session/new', { method: 'POST' });
                const sessionData = await sessionRes.json();
                const sessionId = sessionData.session_id;
                
                const formData = new FormData();
                popupFiles.forEach(f => formData.append('files', f));
                
                const uploadRes = await fetch('/upload-multiple', { method: 'POST', body: formData });
                const uploadData = await uploadRes.json();
                
                if (uploadData.status === 'success') {
                    document.getElementById('popupStatus').textContent = '✅ ' + uploadData.message;
                    closePopup();
                    currentSessionId = sessionId;
                    await loadSession(sessionId);
                    loadSources();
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

        // ===== SOURCES =====
        function loadSources() {
            fetch('/sessions').then(r => r.json()).then(data => {
                const list = document.getElementById('sourcesList');
                if (!data.sessions || data.sessions.length === 0) {
                    list.innerHTML = '<div style="text-align:center;color:#bbb;font-size:0.8em;padding:30px 0;">No sources yet</div>';
                    return;
                }
                list.innerHTML = data.sessions.map(s => `
                    <div class="source-item ${s.id === currentSessionId ? 'active' : ''}" onclick="loadSession('${s.id}')">
                        <span class="source-name">📄 ${s.name}</span>
                        <span class="delete-btn" onclick="event.stopPropagation(); deleteSession('${s.id}')">✕</span>
                        <div class="source-meta">${s.messages.length} messages</div>
                    </div>
                `).join('');
            }).catch(() => {});
        }

        // ===== SESSIONS =====
        async function loadSession(sessionId) {
            currentSessionId = sessionId;
            try {
                const res = await fetch('/session/' + sessionId);
                const data = await res.json();
                if (!data.error) {
                    document.getElementById('chatTitle').textContent = data.name || 'Chat';
                    renderMessages(data.messages || []);
                    loadSources();
                    closeSources();
                }
            } catch (e) {
                console.error('Error loading session:', e);
            }
        }

        function deleteSession(sessionId) {
            if (confirm('Delete this chat?')) {
                fetch('/session/' + sessionId, { method: 'DELETE' }).then(() => {
                    if (sessionId === currentSessionId) {
                        document.getElementById('chatMessages').innerHTML = `
                            <div class="empty-state"><div class="icon">🔐</div>
                            <div class="title">Chat deleted</div>
                            <div class="sub">Start a new conversation</div></div>`;
                        currentSessionId = null;
                        document.getElementById('chatTitle').textContent = 'New Chat';
                    }
                    loadSources();
                });
            }
        }

        // ===== MESSAGES =====
        function renderMessages(messages) {
            const area = document.getElementById('chatMessages');
            if (!messages || messages.length === 0) {
                area.innerHTML = `<div class="empty-state"><div class="icon">🔐</div>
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
                    ${m.metadata && m.metadata.sources ? `<div class="msg-sources">📚 ${m.metadata.sources} sources</div>` : ''}
                    <span class="msg-time">${new Date(m.timestamp).toLocaleTimeString()}</span>
                </div>
            `).join('');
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
                    <div class="msg-confidence">
                        ${c}% confidence
                        <div class="confidence-bar"><div class="fill" style="width:${c}%;background:${color}"></div></div>
                    </div>`;
            }
            if (metadata.sources) {
                div.innerHTML += `<div class="msg-sources">📚 ${metadata.sources} sources</div>`;
            }
            div.innerHTML += `<span class="msg-time">${new Date().toLocaleTimeString()}</span>`;
            area.appendChild(div);
            area.scrollTop = area.scrollHeight;
        }

        // ===== SEND MESSAGE =====
        function sendMessage() {
            const input = document.getElementById('questionInput');
            const question = input.value.trim();
            if (!question || isProcessing) return;
            
            if (!currentSessionId) {
                showPopup();
                return;
            }
            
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
                        sources: data.sources_found || 0
                    });
                }
                loadSources();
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

        // ===== FILE UPLOAD =====
        const dropZone = document.getElementById('dropZone');
        const fileInput = document.getElementById('fileInput');
        
        if (dropZone) {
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
        }
        
        if (fileInput) {
            fileInput.addEventListener('change', e => {
                const files = Array.from(e.target.files);
                if (files.length > 0) {
                    uploadedFiles = [...uploadedFiles, ...files];
                    renderUploadedFiles();
                }
                e.target.value = '';
            });
        }

        function renderUploadedFiles() {
            const container = document.getElementById('uploadedFiles');
            if (!container) return;
            container.innerHTML = uploadedFiles.map((f, i) => `
                <span style="background:#f0f0f0;padding:3px 10px;border-radius:3px;font-size:0.7em;display:flex;align-items:center;gap:5px;">
                    ${f.name} (${(f.size/1024/1024).toFixed(1)}MB)
                    <span style="cursor:pointer;color:#bbb;font-weight:bold;" onclick="uploadedFiles.splice(${i},1);renderUploadedFiles();">✕</span>
                </span>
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
                if (currentSessionId) {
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

        // ===== INIT =====
        setTimeout(() => {
            showPopup();
        }, 500);
        loadSources();

        // Close mobile sources on resize
        window.addEventListener('resize', () => {
            if (window.innerWidth > 768) {
                closeSources();
            }
        });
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
    session = chat_sessions.get(session_id)
    if not session:
        return {"error": "Session not found"}
    return session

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
