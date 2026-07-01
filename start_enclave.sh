#!/bin/bash
# ============================================================
#  ENCLAVE - MASTER START SCRIPT
#  One command to rule them all!
# ============================================================

set -e

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo ""
echo "╔═══════════════════════════════════════════════════════════╗"
echo "║                                                           ║"
echo "║   🔐  E N C L A V E  -  Secure Knowledge Swarm          ║"
echo "║   ═════════════════════════════════════════════════════   ║"
echo "║                                                           ║"
echo "║   📚 Multilingual Support: Hindi, Marathi, English      ║"
echo "║   🤖 AI-Powered with Llama 3.2 3B                       ║"
echo "║   🌈 Rainbow Animations                                  ║"
echo "║                                                           ║"
echo "╚═══════════════════════════════════════════════════════════╝"
echo ""

cd ~/enclave

# Check Docker
if ! command -v docker &> /dev/null; then
    echo -e "${RED}❌ Docker not found. Please install Docker first.${NC}"
    exit 1
fi

# Check Docker is running
if ! docker info &> /dev/null; then
    echo -e "${RED}❌ Docker not running. Please start Docker first.${NC}"
    exit 1
fi

# Start Ollama if needed
echo -e "${BLUE}🔍 Checking Ollama...${NC}"
if ! curl -s http://localhost:11434/api/tags &> /dev/null; then
    echo -e "${YELLOW}🚀 Starting Ollama...${NC}"
    ollama serve &
    sleep 5
fi

# Check if model is available
if ! ollama list | grep -q "llama3.2:3b"; then
    echo -e "${YELLOW}📥 Downloading Llama 3.2 3B model...${NC}"
    ollama pull llama3.2:3b
fi

# Check if container exists
if docker ps -a | grep -q enclave; then
    if docker ps | grep -q enclave; then
        echo -e "${GREEN}✅ Enclave is already running!${NC}"
    else
        echo -e "${YELLOW}⚠️  Starting existing container...${NC}"
        docker start enclave
    fi
else
    echo -e "${BLUE}📦 Building Enclave container...${NC}"
    
    # Check if app.py exists
    if [ ! -f "app.py" ]; then
        echo -e "${RED}❌ app.py not found!${NC}"
        exit 1
    fi
    
    docker build -t enclave .
    echo -e "${BLUE}🚀 Running Enclave...${NC}"
    docker run -d \
        --name enclave \
        --restart unless-stopped \
        --network host \
        -v $(pwd)/data:/app/data \
        enclave
fi

# Wait for startup
echo -e "${BLUE}⏳ Initializing Enclave...${NC}"
sleep 5

# Check status
if docker ps | grep -q enclave; then
    echo ""
    echo -e "${GREEN}✅ Enclave is running successfully!${NC}"
    echo ""
    echo -e "${BLUE}🌐 Open: ${GREEN}http://localhost:8000${NC}"
    echo ""
    echo -e "${YELLOW}📋 Features:${NC}"
    echo "   📄 Upload PDFs (multiple files)"
    echo "   💬 Chat with documents"
    echo "   📊 View Insights"
    echo "   📤 Export as PDF/Markdown/Text"
    echo "   🤖 AI Summary"
    echo "   🌈 Rainbow Animations"
    echo "   🌍 Multilingual (Hindi, Marathi, English)"
    echo ""
    echo -e "${YELLOW}📋 Quick Commands:${NC}"
    echo "   docker stop enclave    - Stop Enclave"
    echo "   docker restart enclave - Restart Enclave"
    echo "   docker logs enclave    - View logs"
    echo "   docker logs -f enclave - Follow logs"
    echo ""
    
    # Open browser
    xdg-open http://localhost:8000 2>/dev/null || echo -e "${YELLOW}Open http://localhost:8000 in your browser${NC}"
else
    echo -e "${RED}❌ Failed to start Enclave. Check logs:${NC}"
    echo "   docker logs enclave"
    exit 1
fi
