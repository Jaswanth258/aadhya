#!/usr/bin/env bash
# Exit on error
set -e

echo ">>> Installing frontend dependencies..."
npm install --prefix frontend

echo ">>> Building frontend..."
# This will run 'tsc -b && vite build' inside the frontend folder
npm run build --prefix frontend

echo ">>> Installing backend dependencies..."
pip install -r backend/requirements.txt

echo ">>> Build complete!"
