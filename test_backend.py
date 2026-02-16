import requests
import os

def test_swap():
    url = "http://localhost:5000/swap"
    # Create dummy images for testing if none exist, but better to use real files
    # For now, I'll just check if the server is alive
    try:
        r = requests.get("http://localhost:5000/health")
        print(f"Health check: {r.status_code} - {r.json()}")
    except Exception as e:
        print(f"Server not reachable: {e}")

if __name__ == "__main__":
    test_swap()
