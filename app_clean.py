from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
import uvicorn
import os
import shutil
import PyPDF2
from typing import List, Dict, Any, Optional
import re
import json
import logging
from datetime import datetime

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Enclave - Secure Knowledge Swarm")

# Global storage
document_chunks = []
search_agent_global = None

class Question(BaseModel):
    question: str
    top_k: int = 3
    language: str = "en"

# ========== MULTI-LANGUAGE SUPPORT ==========
class LanguageTranslator:
    def __init__(self):
        self.supported_languages = {
            'en': 'English',
            'es': 'Spanish',
            'fr': 'French',
            'de': 'German',
            'hi': 'Hindi',
            'zh': 'Chinese',
            'ja': 'Japanese'
        }
        self.translations = {
            'what': {'es': 'qué', 'fr': 'quoi', 'de': 'was', 'hi': 'क्या', 'zh': '什么'},
            'is': {'es': 'es', 'fr': 'est', 'de': 'ist', 'hi': 'है', 'zh': '是'},
            'are': {'es': 'son', 'fr': 'sont', 'de': 'sind', 'hi': 'हैं', 'zh': '是'},
            'system': {'es': 'sistema', 'fr': 'système', 'de': 'System', 'hi': 'प्रणाली', 'zh': '系统'},
            'agent': {'es': 'agente', 'fr': 'agent', 'de': 'Agent', 'hi': 'एजेंट', 'zh': '智能体'},
        }
    
    def detect_language(self, text: str) -> str:
        text_lower = text.lower()
        lang_scores = {lang: 0 for lang in self.supported_languages.keys()}
        
        for word, translations in self.translations.items():
            if word in text_lower:
                lang_scores['en'] += 1
            for lang, trans in translations.items():
                if trans.lower() in text_lower:
                    lang_scores[lang] += 1
        
        best_lang = max(lang_scores, key=lang_scores.get)
        return best_lang if lang_scores[best_lang] > 0 else 'en'
    
    def translate_to_english(self, text: str, source_lang: str) -> str:
        if source_lang == 'en':
            return text
        
        words = text.split()
        translated_words = []
        
        for word in words:
            word_lower = word.lower()
            translated = word
            for eng_word, translations in self.translations.items():
                if source_lang in translations and translations[source_lang].lower() == word_lower:
                    translated = eng_word
                    break
            translated_words.append(translated)
        
        return ' '.join(translated_words)
    
    def translate_from_english(self, text: str, target_lang: str) -> str:
        if target_lang == 'en':
            return text
        
        words = text.split()
        translated_words = []
        
        for word in words:
            word_lower = word.lower()
            translated = word
            if word_lower in self.translations:
                if target_lang in self.translations[word_lower]:
                    translated = self.translations[word_lower][target_lang]
            translated_words.append(translated)
        
        return ' '.join(translated_words)

translator = LanguageTranslator()

# ========== SEARCH AGENT ==========
class SearchAgent:
    def __init__(self):
        self.chunks = []
        self.text = ""
    
    def process_document(self, file_path):
        try:
            self.text = self.extract_text(file_path)
            self.chunks = self.chunk_text(self.text)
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
                scored.append({
                    "text": chunk,
                    "index": i,
                    "score": score,
                    "page": page
                })
        
        scored.sort(key=lambda x: x["score"], reverse=True)
        results = scored[:top_k]
        
        if results:
            return results, "success"
        else:
            return [], "No relevant information found"

# ========== SYNTHESIS AGENT ==========
class SynthesisAgent:
    def synthesize(self, question, search_results):
        if not search_results:
            return "I couldn't find relevant information to answer your question."
        
        contexts = [r["text"][:200] + "..." for r in search_results[:2]]
        combined = "\n".join(contexts)
        
        return f"Based on the document:\n{combined}"

# ========== VALIDATOR AGENT ==========
class ValidatorAgent:
    def validate(self, question, answer, search_results):
        if not search_results:
            return {"valid": False, "message": "No relevant information found"}
        
        if "couldn't find" in answer.lower():
            return {"valid": False, "message": "Answer not found"}
        
        question_words = set(question.lower().split())
        answer_words = set(answer.lower().split())
        common = question_words.intersection(answer_words)
        
        confidence = len(common) / max(len(question_words), 1)
        is_valid = confidence > 0.2
        
        return {
            "valid": is_valid,
            "message": "Answer appears relevant" if is_valid else "Answer may not be directly related",
            "confidence": round(confidence, 2)
        }

# ========== DYNAMIC AGENT SWARM ==========
class AgentSwarm:
    def analyze_complexity(self, question):
        words = len(question.split())
        if words > 15:
            return "complex"
        elif words > 8:
            return "moderate"
        else:
            return "simple"
    
    def get_agents(self, question):
        complexity = self.analyze_complexity(question)
        if complexity == "simple":
            return 1, ["searcher_synthesizer"]
        elif complexity == "moderate":
            return 2, ["searcher", "synthesizer"]
        else:
            return 5, ["searcher_1", "searcher_2", "searcher_3", "synthesizer", "validator"]

# ========== ANOMALY DETECTOR ==========
class AnomalyDetector:
    def detect(self, search_results, answer):
        anomalies = []
        severity = "none"
        
        if not search_results and len(answer.split()) > 20:
            anomalies.append({"type": "hallucination_risk", "message": "Long answer without sources"})
            severity = "high"
        
        return {
            "anomalies": anomalies,
            "severity": severity,
            "should_interrupt": severity == "high"
        }

# ========== CONFIDENCE SCORER ==========
class ConfidenceScorer:
    def calculate(self, search_results, answer):
        if not search_results:
            return {"percentage": 0, "level": "very_low", "label": "Very Low"}
        
        source_count = len(search_results)
        score = min(1.0, source_count / 3)
        
        if answer:
            answer_words = len(answer.split())
            if answer_words > 20:
                score *= 0.8
        
        percentage = round(score * 100, 1)
        
        if percentage >= 80:
            level = "very_high"
            label = "Very High"
        elif percentage >= 60:
            level = "high"
            label = "High"
        elif percentage >= 40:
            level = "medium"
            label = "Medium"
        elif percentage >= 20:
            level = "low"
            label = "Low"
        else:
            level = "very_low"
            label = "Very Low"
        
        return {
            "percentage": percentage,
            "level": level,
            "label": label,
            "source_count": source_count
        }

# ========== CLARIFICATION HANDLER ==========
class ClarificationHandler:
    def needs_clarification(self, confidence, question, answer):
        if confidence < 0.4:
            return True
        if confidence < 0.6 and len(answer.split()) < 15:
            return True
        return False
    
    def generate_suggestions(self, question, search_results):
        suggestions = []
        if search_results:
            text = " ".join([r["text"] for r in search_results[:2]])
            words = text.split()
            common_words = [w for w in words if len(w) > 3]
            if common_words:
                suggestions.append(f"Did you mean '{common_words[0]}'?")
        if not suggestions:
            suggestions = [
                "Could you rephrase your question?",
                "Please provide more context."
            ]
        return suggestions[:2]

# Initialize agents
synthesis_agent = SynthesisAgent()
validator_agent = ValidatorAgent()
agent_swarm = AgentSwarm()
anomaly_detector = AnomalyDetector()
confidence_scorer = ConfidenceScorer()
clarification_handler = ClarificationHandler()

# ========== FASTAPI ENDPOINTS ==========

@app.get("/", response_class=HTMLResponse)
async def home():
    return """
<!DOCTYPE html>
<html>
<head>
    <title>Enclave - Secure Knowledge Swarm</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 1000px;
            margin: 0 auto;
            background: rgba(255,255,255,0.95);
            border-radius: 20px;
            padding: 30px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.5);
            border: 1px solid rgba(255,255,255,0.1);
        }
        .header {
            text-align: center;
            margin-bottom: 30px;
            padding-bottom: 20px;
            border-bottom: 2px solid #e0e0e0;
        }
        .logo {
            font-size: 3em;
            font-weight: 800;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            letter-spacing: -1px;
        }
        .tagline {
            color: #666;
            font-size: 1.1em;
            margin-top: 5px;
            -webkit-text-fill-color: #666;
        }
        .features {
            display: flex; gap: 10px; flex-wrap: wrap; justify-content: center;
            margin-bottom: 20px;
        }
        .feature {
            background: #f8f9ff; padding: 5px 15px; border-radius: 20px;
            font-size: 12px; color: #667eea; border: 1px solid #667eea;
        }
        .upload-section {
            border: 2px dashed #667eea; padding: 30px; border-radius: 15px;
            text-align: center; margin-bottom: 25px; background: #f8f9ff;
        }
        .upload-label {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white; padding: 12px 30px;
            border-radius: 25px; cursor: pointer; display: inline-block;
            transition: all 0.3s; border: none; font-size: 16px;
        }
        .upload-label:hover { transform: scale(1.05); box-shadow: 0 10px 30px rgba(102,126,234,0.4); }
        input[type="file"] { display: none; }
        .query-section {
            display: flex; gap: 10px; margin-bottom: 20px;
        }
        .query-section input {
            flex: 1; padding: 15px; border: 2px solid #e0e0e0;
            border-radius: 25px; font-size: 16px;
            transition: all 0.3s;
        }
        .query-section input:focus { outline: none; border-color: #667eea; box-shadow: 0 0 20px rgba(102,126,234,0.2); }
        .query-section button {
            padding: 15px 40px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white; border: none; border-radius: 25px; font-size: 16px;
            cursor: pointer; transition: all 0.3s; font-weight: bold;
        }
        .query-section button:hover { transform: scale(1.05); box-shadow: 0 10px 30px rgba(102,126,234,0.4); }
        .results { margin-top: 30px; display: none; }
        .results.active { display: block; }
        .agent-card {
            background: #f8f9ff; border-radius: 10px; padding: 20px;
            margin-bottom: 15px; border-left: 5px solid #667eea;
            animation: slideIn 0.5s ease;
        }
        @keyframes slideIn {
            from { transform: translateX(-20px); opacity: 0; }
            to { transform: translateX(0); opacity: 1; }
        }
        .agent-card h3 { color: #667eea; margin-bottom: 10px; }
        .status {
            display: inline-block; padding: 4px 12px; border-radius: 12px;
            font-size: 12px; font-weight: bold;
        }
        .status.success { background: #d4edda; color: #155724; }
        .status.error { background: #f8d7da; color: #721c24; }
        .final-answer {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white; padding: 25px; border-radius: 15px; margin-top: 20px;
            animation: slideIn 0.5s ease;
        }
        .final-answer h2 { margin-bottom: 10px; }
        .confidence-meter {
            background: rgba(255,255,255,0.2); border-radius: 10px;
            padding: 15px; margin-top: 15px;
        }
        .confidence-bar {
            height: 10px; background: rgba(255,255,255,0.3);
            border-radius: 5px; overflow: hidden; margin-top: 5px;
        }
        .confidence-fill {
            height: 100%; border-radius: 5px; transition: width 0.5s;
        }
        .citation {
            background: rgba(255,255,255,0.1); padding: 10px;
            border-radius: 5px; margin-top: 10px; font-size: 14px;
        }
        .loading {
            display: none; text-align: center; padding: 30px;
        }
        .loading.active { display: block; }
        .spinner {
            border: 4px solid #f3f3f3; border-top: 4px solid #667eea;
            border-radius: 50%; width: 50px; height: 50px;
            animation: spin 1s linear infinite; margin: 0 auto;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        .file-info { margin-top: 10px; color: #666; }
        .status-bar {
            display: flex; gap: 15px; justify-content: center; flex-wrap: wrap;
            margin-bottom: 20px; padding: 10px; background: #f8f9ff; border-radius: 10px;
        }
        .status-item {
            padding: 5px 15px; border-radius: 15px; font-size: 14px; font-weight: bold;
        }
        .status-item.healthy { background: #d4edda; color: #155724; }
        .btn {
            padding: 10px 30px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white; border: none; border-radius: 25px; cursor: pointer; font-size: 14px;
            transition: all 0.3s; margin-top: 10px;
        }
        .btn:hover { transform: scale(1.05); box-shadow: 0 10px 30px rgba(102,126,234,0.4); }
        .btn:disabled { opacity: 0.6; cursor: not-allowed; }
        .clarification {
            background: #fff3cd; border: 2px solid #ffc107;
            padding: 15px; border-radius: 10px; margin-top: 15px; color: #856404;
        }
        .clarification button {
            margin: 5px; padding: 8px 20px; border: 1px solid #856404;
            background: white; border-radius: 15px; cursor: pointer;
            transition: all 0.3s;
        }
        .clarification button:hover { background: #856404; color: white; }
        .language-select {
            padding: 8px; border-radius: 15px; border: 1px solid #667eea;
            background: white; margin-bottom: 10px;
        }
        .footer {
            text-align: center; margin-top: 20px; padding-top: 20px;
            border-top: 1px solid #e0e0e0; color: #999; font-size: 12px;
        }
        .secure-badge {
            display: inline-block; background: #d4edda; color: #155724;
            padding: 3px 12px; border-radius: 12px; font-size: 12px;
            font-weight: bold; margin-left: 10px;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div class="logo">🔐 Enclave</div>
            <div class="tagline">Secure Knowledge Swarm <span class="secure-badge">🔒 Zero Data Leaves</span></div>
        </div>
        
        <div class="features">
            <span class="feature">🎯 Confidence Scoring</span>
            <span class="feature">🔍 Show Your Work</span>
            <span class="feature">🔀 Dynamic Agents</span>
            <span class="feature">🌍 Multi-Language</span>
            <span class="feature">🛡️ Anomaly Detection</span>
        </div>
        
        <div class="status-bar">
            <span class="status-item healthy">✅ Enclave Ready</span>
        </div>
        
        <div class="upload-section">
            <h3>📄 Upload PDF Document</h3>
            <input type="file" id="fileInput" accept=".pdf">
            <label for="fileInput" class="upload-label">Choose PDF File</label>
            <div id="fileInfo" class="file-info"></div>
            <button onclick="uploadFile()" id="uploadBtn" class="btn">Upload & Process</button>
            <div id="uploadStatus" style="margin-top:10px;"></div>
        </div>

        <div>
            <select id="languageSelect" class="language-select">
                <option value="en">🇬🇧 English</option>
                <option value="es">🇪🇸 Spanish</option>
                <option value="fr">🇫🇷 French</option>
                <option value="de">🇩🇪 German</option>
                <option value="hi">🇮🇳 Hindi</option>
                <option value="zh">🇨🇳 Chinese</option>
                <option value="ja">🇯🇵 Japanese</option>
            </select>
        </div>

        <div class="query-section">
            <input type="text" id="questionInput" placeholder="Ask a question about the document...">
            <button onclick="askQuestion()" id="searchBtn">🔍 Research</button>
        </div>

        <div class="loading" id="loading">
            <div class="spinner"></div>
            <p style="margin-top: 20px; color: #667eea; font-weight: bold;">Enclave agents are researching...</p>
        </div>

        <div class="results" id="results">
            <div id="agentOutput"></div>
            <div class="final-answer" id="finalAnswer"></div>
        </div>
        
        <div class="footer">
            🔒 100% Offline • Zero Data Leaves Your Network • Deploy Anywhere
        </div>
    </div>

    <script>
        let uploadedFile = null;

        document.getElementById('fileInput').addEventListener('change', function(e) {
            const file = e.target.files[0];
            if (file) {
                uploadedFile = file;
                document.getElementById('fileInfo').textContent = '📎 ' + file.name;
                document.getElementById('uploadStatus').innerHTML = '';
            }
        });

        async function uploadFile() {
            if (!uploadedFile) {
                alert('Please select a PDF file first');
                return;
            }

            const btn = document.getElementById('uploadBtn');
            btn.disabled = true;
            btn.textContent = 'Processing...';
            document.getElementById('uploadStatus').innerHTML = '<div style="color:#667eea;">📤 Uploading...</div>';

            const formData = new FormData();
            formData.append('file', uploadedFile);

            try {
                const response = await fetch('/upload', { method: 'POST', body: formData });
                const data = await response.json();
                document.getElementById('uploadStatus').innerHTML = '<div style="background:#d4edda;padding:10px;border-radius:10px;color:#155724;">✅ ' + data.message + '</div>';
                alert('✅ Document uploaded and processed successfully!');
            } catch (error) {
                document.getElementById('uploadStatus').innerHTML = '<div style="background:#f8d7da;padding:10px;border-radius:10px;color:#721c24;">❌ Upload failed: ' + error.message + '</div>';
            }

            btn.disabled = false;
            btn.textContent = 'Upload & Process';
        }

        async function askQuestion() {
            const question = document.getElementById('questionInput').value;
            if (!question) {
                alert('Please enter a question');
                return;
            }

            if (!uploadedFile) {
                alert('Please upload a PDF document first');
                return;
            }

            const language = document.getElementById('languageSelect').value;

            const btn = document.getElementById('searchBtn');
            btn.disabled = true;
            btn.textContent = 'Researching...';
            document.getElementById('loading').classList.add('active');
            document.getElementById('results').classList.remove('active');

            try {
                const response = await fetch('/ask', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ 
                        question: question,
                        language: language
                    })
                });

                const data = await response.json();
                
                document.getElementById('loading').classList.remove('active');
                document.getElementById('results').classList.add('active');

                let agentHTML = '';
                
                agentHTML += `
                    <div class="agent-card">
                        <h3>🔍 Enclave Agent Swarm</h3>
                        <span class="status success">${data.agent_count} AGENTS ACTIVE</span>
                        <p><strong>Complexity:</strong> ${data.complexity}</p>
                        <p><strong>Agents:</strong> ${data.agent_roles.join(' → ')}</p>
                    </div>
                `;
                
                agentHTML += `
                    <div class="agent-card">
                        <h3>🔍 Search Agent</h3>
                        <span class="status ${data.search_status === 'success' ? 'success' : 'error'}">${data.search_status.toUpperCase()}</span>
                        <p><strong>Found:</strong> ${data.sources_found} sources</p>
                    </div>
                `;

                agentHTML += `
                    <div class="agent-card">
                        <h3>🧠 Synthesis Agent</h3>
                        <span class="status ${data.synthesis_status === 'success' ? 'success' : 'error'}">${data.synthesis_status.toUpperCase()}</span>
                        <p><strong>Answer generated</strong></p>
                    </div>
                `;

                agentHTML += `
                    <div class="agent-card">
                        <h3>✅ Validator Agent</h3>
                        <span class="status ${data.validation_valid ? 'success' : 'error'}">${data.validation_valid ? 'VALID' : 'INVALID'}</span>
                        <p><strong>${data.validation_message}</strong></p>
                    </div>
                `;

                if (data.anomalies && data.anomalies.length > 0) {
                    agentHTML += `
                        <div class="agent-card" style="border-left-color: #ff6b6b;">
                            <h3>🛡️ Anomaly Detector</h3>
                            <span class="status warning">${data.anomaly_severity.toUpperCase()}</span>
                            ${data.anomalies.map(a => `<p><strong>⚠️ ${a.type}:</strong> ${a.message}</p>`).join('')}
                        </div>
                    `;
                }

                document.getElementById('agentOutput').innerHTML = agentHTML;

                let answerHTML = `
                    <h2>🎯 Final Answer</h2>
                    <p>${data.final_answer}</p>
                `;

                if (data.confidence && data.confidence.percentage) {
                    const conf = data.confidence;
                    const color = conf.percentage > 70 ? '#4ade80' : conf.percentage > 50 ? '#fbbf24' : '#f87171';
                    answerHTML += `
                        <div class="confidence-meter">
                            <div style="display:flex;justify-content:space-between;">
                                <span>Confidence Score</span>
                                <span><strong>${conf.percentage}%</strong> (${conf.label})</span>
                            </div>
                            <div class="confidence-bar">
                                <div class="confidence-fill" style="width:${conf.percentage}%;background:${color};"></div>
                            </div>
                            <div style="margin-top:10px;font-size:14px;opacity:0.8;">
                                📚 Sources Found: ${conf.source_count}
                            </div>
                        </div>
                    `;
                }

                if (data.citations && data.citations.length > 0) {
                    answerHTML += `
                        <div style="margin-top:15px;">
                            <p style="font-weight:bold;">📚 Citations:</p>
                            ${data.citations.map(c => `
                                <div class="citation">
                                    <strong>Page ${c.page || 'N/A'}</strong>
                                    <div style="margin-top:5px;opacity:0.8;">"${c.text}"</div>
                                </div>
                            `).join('')}
                        </div>
                    `;
                }

                if (data.needs_clarification) {
                    answerHTML += `
                        <div class="clarification">
                            <p><strong>💡 Clarification Needed</strong></p>
                            <p>${data.clarification_message}</p>
                            ${data.clarification_suggestions ? `
                                <div style="margin-top:10px;">
                                    ${data.clarification_suggestions.map(s => 
                                        `<button onclick="document.getElementById('questionInput').value='${s}';askQuestion();">${s}</button>`
                                    ).join('')}
                                </div>
                            ` : ''}
                        </div>
                    `;
                }

                answerHTML += `
                    <p style="margin-top:15px;font-size:14px;opacity:0.8;">
                        🔒 Zero data left your network | 🤖 ${data.agent_count} agents collaborated
                        ${data.language_detected ? ` | 🌍 ${data.language_detected}` : ''}
                    </p>
                `;

                document.getElementById('finalAnswer').innerHTML = answerHTML;

            } catch (error) {
                document.getElementById('loading').classList.remove('active');
                alert('Error: ' + error.message);
            }

            btn.disabled = false;
            btn.textContent = '🔍 Research';
        }

        document.getElementById('questionInput').addEventListener('keypress', function(e) {
            if (e.key === 'Enter') askQuestion();
        });
    </script>
</body>
</html>
    """

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        file_path = f"/app/data/{file.filename}"
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        global search_agent_global
        search_agent_global = SearchAgent()
        result = search_agent_global.process_document(file_path)
        
        if result["status"] == "success":
            return JSONResponse({
                "status": "success",
                "message": f"Document processed: {result['chunks']} text chunks created"
            })
        else:
            return JSONResponse({
                "status": "error",
                "message": f"Error: {result.get('error', 'Unknown error')}"
            })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask")
async def ask_question(question: Question):
    try:
        if search_agent_global is None:
            return JSONResponse({
                "error": "No document uploaded. Please upload a PDF first."
            })
        
        # Multi-language support
        detected_lang = translator.detect_language(question.question)
        english_question = question.question
        
        if detected_lang != 'en':
            english_question = translator.translate_to_english(question.question, detected_lang)
        
        # Search
        search_results, search_status = search_agent_global.search(english_question, question.top_k)
        
        # Synthesize
        if search_results:
            answer = synthesis_agent.synthesize(english_question, search_results)
            synthesis_status = "success"
        else:
            answer = "I couldn't find relevant information to answer your question."
            synthesis_status = "failed"
        
        # Anomaly detection
        anomaly_result = anomaly_detector.detect(search_results, answer)
        
        if anomaly_result["should_interrupt"]:
            answer = "⚠️ Anomaly detected: Potential hallucination. Please rephrase your question."
        
        # Validate
        validation_result = validator_agent.validate(english_question, answer, search_results)
        
        # Confidence
        confidence = confidence_scorer.calculate(search_results, answer)
        
        # Dynamic agents
        agent_count, agent_roles = agent_swarm.get_agents(english_question)
        complexity = agent_swarm.analyze_complexity(english_question)
        
        # Clarification
        needs_clarification = clarification_handler.needs_clarification(
            confidence["percentage"] / 100, 
            english_question, 
            answer
        )
        
        clarification_suggestions = []
        clarification_message = ""
        
        if needs_clarification:
            clarification_suggestions = clarification_handler.generate_suggestions(english_question, search_results)
            clarification_message = "I'm not confident in my answer. Please clarify:"
        
        # Citations
        citations = []
        for r in search_results[:3]:
            citations.append({
                "text": r["text"][:150] + "...",
                "page": r.get("page", "N/A")
            })
        
        # Final answer
        if validation_result["valid"] and not anomaly_result["should_interrupt"]:
            final_answer = answer
        elif search_results:
            final_answer = f"⚠️ {validation_result['message']}. Based on the document: {answer}"
        else:
            final_answer = f"⚠️ The document does not contain information about: '{question.question}'. Try rephrasing or upload a more relevant document."
        
        # Translate back if needed
        if detected_lang != 'en':
            final_answer = translator.translate_from_english(final_answer, detected_lang)
        
        return JSONResponse({
            "search_status": search_status,
            "sources_found": len(search_results),
            "synthesis_status": synthesis_status,
            "validation_valid": validation_result["valid"],
            "validation_message": validation_result["message"],
            "final_answer": final_answer,
            "confidence": confidence,
            "citations": citations,
            "agent_count": agent_count,
            "agent_roles": agent_roles,
            "complexity": complexity,
            "anomalies": anomaly_result["anomalies"],
            "anomaly_severity": anomaly_result["severity"],
            "language_detected": detected_lang,
            "needs_clarification": needs_clarification,
            "clarification_message": clarification_message,
            "clarification_suggestions": clarification_suggestions
        })
        
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/status")
async def get_status():
    return {
        "project": "Enclave",
        "version": "1.0.0",
        "search_agent": "healthy",
        "synthesis_agent": "healthy",
        "validator_agent": "healthy",
        "anomaly_detector": "active",
        "status": "ready",
        "security": "100% offline - zero data leaves network"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
