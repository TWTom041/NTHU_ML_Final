"""Send one image + text request to the local vLLM server and report latency/throughput.

    uv run python smoke_request.py <image_path> [port]
"""

import base64
import sys
import time

from openai import OpenAI

image_path = sys.argv[1]
port = sys.argv[2] if len(sys.argv) > 2 else "8001"
client = OpenAI(api_key="EMPTY", base_url=f"http://127.0.0.1:{port}/v1")
model = client.models.list().data[0].id
data = base64.b64encode(open(image_path, "rb").read()).decode()
start = time.perf_counter()
response = client.chat.completions.create(
    model=model,
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
                {"type": "text", "text": "Which object is on the far left of this image? Answer in one sentence."},
            ],
        }
    ],
    max_completion_tokens=2048,
)
elapsed = time.perf_counter() - start
usage = response.usage
print(response.choices[0].message.content[-600:])
print(
    f"model={model} seconds={elapsed:.1f} prompt_tokens={usage.prompt_tokens} "
    f"completion_tokens={usage.completion_tokens} decode_tok_per_s={usage.completion_tokens / elapsed:.1f}"
)
