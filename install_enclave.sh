#!/bin/bash
# ============================================================
#  ENCLAVE - Installation Script
#  One command to set up Enclave on any system
# ============================================================

set -e

echo ""
echo "╔═══════════════════════════════════════════════════════════╗"
echo "║                                                           ║"
echo "║   🔐  E N C L A V E  -  Installation                    ║"
echo "║   ═════════════════════════════════════════════════════   ║"
echo "║                                                           ║"
echo "╚═══════════════════════════════════════════════════════════╝"
echo ""

# Check Docker
if ! command -v docker &> /dev/null; then
    echo "❌ Docker not found. Installing Docker..."
    curl -fsSL https://get.docker.com -o get-docker.sh
    sudo sh get-docker.sh
    sudo usermod -aG docker $USER
    echo "✅ Docker installed. Please log out and back in, then run this script again."
    exit 1
fi

# Clone or create project
if [ ! -d ~/enclave ]; then
    echo "📁 Creating Enclave project..."
    mkdir -p ~/enclave
    cd ~/enclave
else
    cd ~/enclave
fi

# Run the start script
./run_enclave.sh
