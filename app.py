"""
Hugging Face Spaces Root Entry Point
Delegates execution to dashboard/app.py
"""

import sys
import os
from pathlib import Path

# Add project root and src to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Execute dashboard app
from dashboard.app import main

if __name__ == "__main__":
    main()
