"""Launch one local Streamlit server or reopen its existing tab."""
import os
import sys
import webbrowser
from pathlib import Path

import psutil
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:18417"


def main():
    os.chdir(ROOT)
    try:
        response = requests.get(URL + "/_stcore/health", timeout=2, allow_redirects=False)
    except requests.ConnectionError:
        os.execv(sys.executable, [sys.executable, "-m", "streamlit", "run", "app/main.py",
                                 "--server.address", "127.0.0.1", "--server.port", "18417",
                                 "--server.headless", "false", "--browser.gatherUsageStats", "false"])
    if response.text.strip() == "ok":
        for proc in psutil.process_iter(["cmdline", "cwd"]):
            args = proc.info["cmdline"] or []
            if ("streamlit" in args and "18417" in args and
                    "app/main.py" in args and Path(proc.info["cwd"] or "/")==ROOT):
                print(URL)
                webbrowser.open(URL)
                return
    sys.exit("Port 18417 occupé. Aucun autre service modifié.")


if __name__=="__main__":
    main()
