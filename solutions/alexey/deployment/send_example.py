"""Submit one fresh synthetic minute to the local acceptance process."""
import time
import httpx
from .check_submission import ready

if __name__=="__main__":
    with httpx.Client(timeout=10,trust_env=False,follow_redirects=False) as client:
        reply=client.post("http://127.0.0.1:8000/v1/windows",json=ready(time.time_ns()//1000000))
        reply.raise_for_status()
        print(reply.json())
