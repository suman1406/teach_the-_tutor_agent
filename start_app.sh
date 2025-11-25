#!/bin/bash

# Setup and Start Script

echo "Setting up Backend..."
# cd backend
# Install dependencies including the local package in editable mode
# pip install -e .
# Ensure livekit-murf is installed (sometimes not picked up if not in pyproject.toml correctly)
# pip install livekit-murf
# cd ..

echo "Setting up Frontend..."
# cd frontend
# Install frontend dependencies
# npm install
# cd ..

echo "Starting Services..."

# Start LiveKit Server (if needed locally, otherwise assume cloud or running)
livekit-server --dev &

echo "Waiting for LiveKit Server to start..."
# Wait for port 7880 to be open (simple sleep loop as netcat might not be available)
sleep 5

# Start Backend Agent
echo "Starting Backend Agent..."
(cd backend && python src/agent.py dev) &

# Start Frontend
echo "Starting Frontend..."
(cd frontend && npm run dev) &

# Wait for all background jobs
wait