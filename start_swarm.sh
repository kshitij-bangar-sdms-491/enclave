#!/bin/bash
echo "🚀 Starting Multi-Agent Research Swarm..."

cd ~/multi-agent-swarm

# Check if container exists and remove if stopped
if docker ps -a | grep -q swarm; then
    echo "📦 Removing existing container..."
    docker rm swarm 2>/dev/null
fi

# Build image if needed
if ! docker images | grep -q multi-agent-swarm; then
    echo "📦 Building Docker image..."
    docker build -t multi-agent-swarm .
fi

# Run container
echo "🚀 Running container..."
docker run -d \
  --name swarm \
  --restart unless-stopped \
  -p 8000:8000 \
  -v $(pwd)/data:/app/data \
  multi-agent-swarm

# Wait for startup
echo "⏳ Waiting for startup..."
sleep 5

# Check status
echo "✅ System status:"
curl -s http://localhost:8000/status | python3 -m json.tool

echo ""
echo "🌐 Open browser at: http://localhost:8000"
xdg-open http://localhost:8000 2>/dev/null || echo "Open http://localhost:8000 in your browser"
