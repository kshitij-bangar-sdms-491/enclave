# 🔐 Enclave - Secure Knowledge Swarm

[![Version](https://img.shields.io/badge/version-3.0.0-blue)]()
[![Python](https://img.shields.io/badge/python-3.9-green)]()
[![Docker](https://img.shields.io/badge/docker-ready-blue)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()

## 📖 What is Enclave?

**Enclave** is a **containerized, offline, multi-agent research system** that processes PDF documents and answers questions using specialized AI agents - all **100% offline** with **zero data leaving your network**.

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📄 **Multi-PDF Support** | Upload and search across multiple documents |
| 🧠 **AI-Powered Answers** | Using Llama 3.2 3B (local SLM) |
| 🌍 **Multilingual Support** | Hindi, Marathi, English & more |
| 📊 **Confidence Scoring** | See reliability percentage |
| 📤 **Export** | PDF, Markdown, Plain Text |
| 📈 **Insights Dashboard** | Chat analytics & stats |
| 🎤 **Voice Assistant** | Speak questions, listen to answers |
| 🌈 **Rainbow Animations** | Beautiful UI effects |
| 🔒 **100% Offline** | Zero data leaves your network |
| 🐳 **Containerized** | One-command deployment |

## 🚀 Quick Start

### One Command to Run

```bash
enclave
```

### Manual Start

```bash
cd ~/enclave
docker build -t enclave .
docker run -d --name enclave --restart unless-stopped --network host -v $(pwd)/data:/app/data enclave
```

### Access

🌐 **http://localhost:8000**

## 🛠️ Technology Stack

| Component | Technology |
|-----------|------------|
| **Backend** | Python 3.9 + FastAPI |
| **Frontend** | HTML5 + CSS3 + JavaScript |
| **AI Model** | Llama 3.2 3B (via Ollama) |
| **Container** | Docker |
| **PDF Processing** | PyPDF2 |
| **PDF Export** | ReportLab / FPDF |

## 📁 Project Structure

```
enclave/
├── app.py                 # Main application
├── app_enhanced.html      # UI HTML
├── Dockerfile            # Container config
├── requirements.txt      # Python dependencies
├── start_enclave.sh      # One-command start
├── README.md            # This file
└── data/                # Persistent data storage
```

## 🔒 Security Features

- ✅ **100% Offline Processing**
- ✅ **Zero Data Leaves Your Network**
- ✅ **No External API Calls**
- ✅ **All Processing Local**
- ✅ **FOSS Only** - No Proprietary Software

## 📄 License

**MIT License** - Free and Open Source

---

🔒 **100% Offline · Zero Data Leaves · FOSS Only**
