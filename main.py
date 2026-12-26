import json
import os
import requests


class SimpleLLMClient:
    """A lightweight client for OpenAI-compatible local or cloud LLM APIs."""

    def __init__(self, base_url: str = "http://localhost:8080/v1", api_key: str = "no-key"):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def chat(self, prompt: str, model: str = "default", temperature: float = 0.7) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }

        try:
            response = requests.post(url, headers=headers, data=json.dumps(payload), timeout=30)
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except requests.exceptions.RequestException as exc:
            return f"Connection error: {exc}"


if __name__ == "__main__":
    # Example usage with a local server (e.g., llama.cpp server)
    endpoint = os.getenv("LLM_BASE_URL", "http://localhost:8080/v1")
    client = SimpleLLMClient(base_url=endpoint)

    print("Sending test prompt...")
    reply = client.chat("Explain open-source software in two short sentences.")
    print("\nResponse:\n", reply)
