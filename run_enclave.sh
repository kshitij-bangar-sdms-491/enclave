#!/bin/bash
echo "🔐 Starting Enclave..."
cd ~/enclave

if docker ps -a | grep -q enclave; then
    docker start enclave
else
    docker build -t enclave .
    docker run -d --name enclave --restart unless-stopped -p 8000:8000 -v $(pwd)/data:/app/data enclave
fi

sleep 3
echo "✅ Enclave is running!"
echo "🌐 Open: http://localhost:8000"
xdg-open http://localhost:8000 2>/dev/null || echo "Open http://localhost:8000 in your browser"
