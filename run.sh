#!/usr/bin/env bash
echo ""
echo " ============================================"
echo "   واحة الابتكار   ASCII ART CAMERA"
echo " ============================================"
echo ""

# Check Python 3
if ! command -v python3 &>/dev/null; then
    echo " [ERROR] python3 not found. Install from https://python.org"
    exit 1
fi

# Install deps
echo " Installing dependencies..."
pip3 install -r requirements.txt -q 2>/dev/null \
  || pip3 install -r requirements.txt -q --break-system-packages 2>/dev/null \
  || { echo " [ERROR] pip install failed"; exit 1; }

echo " Starting server at http://localhost:5000"
echo " Press CTRL+C to stop."
echo ""

# Open browser in background after 2 s
(sleep 2 && (open http://localhost:5000 2>/dev/null \
          || xdg-open http://localhost:5000 2>/dev/null \
          || echo " Browser: open http://localhost:5000 manually")) &

python3 app.py
