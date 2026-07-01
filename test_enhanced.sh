#!/bin/bash
echo "🧪 Testing Enhanced Features..."

echo -e "\n1️⃣ Testing Confidence Scoring:"
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is AI?"}' | python3 -c "import sys, json; d=json.load(sys.stdin); print(f\"Confidence: {d['confidence']['percentage']}%\")"

echo -e "\n2️⃣ Testing Dynamic Agent Swarm:"
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Explain the complete architecture of multi-agent systems with all components"}' | python3 -c "import sys, json; d=json.load(sys.stdin); print(f\"Agents Used: {d['agent_count']} ({d['complexity']} complexity)\")"

echo -e "\n3️⃣ Testing Multi-Language (Spanish):"
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Qué es la inteligencia artificial?"}' | python3 -c "import sys, json; d=json.load(sys.stdin); print(f\"Language: {d.get('language_detected', 'en')}\")"

echo -e "\n4️⃣ Testing Anomaly Detection:"
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is quantum physics?"}' | python3 -c "import sys, json; d=json.load(sys.stdin); print(f\"Anomalies: {d.get('anomaly_severity', 'none')}\")"

echo -e "\n✅ All features tested!"
