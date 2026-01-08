from fastapi import FastAPI
from pydantic import BaseModel
import socket
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from typing import List, Union

def check_internet(host="8.8.8.8", port=53, timeout=3):
    try:
        socket.setdefaulttimeout(timeout)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect((host, port))
        return True
    except Exception:
        return False

# 本地模型路径
LOCAL_MODEL_PATH = "./model"

# --- 网络连通性测试 ---
internet_ok = check_internet()
print("【Internet Connectivity Test】:",
      "CONNECTED" if internet_ok else "OFFLINE / BLOCKED")

# --- 模型加载（从本地加载，无需网络）---
print(f"从本地加载模型：{LOCAL_MODEL_PATH}")

model = LLM(
    model=LOCAL_MODEL_PATH,
    dtype="float16",
    max_model_len=1024,
    max_num_seqs=384,
    gpu_memory_utilization=0.95,
    enable_chunked_prefill=True,
    max_num_batched_tokens=40960,
    enable_prefix_caching=True,
    seed=42
)

tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH, trust_remote_code=True)

sampling_params = SamplingParams(
    max_tokens=1024,
    temperature=0.0,     # 等价 do_sample=False
)

# warmup
test = tokenizer.apply_chat_template(
    [{"role": "user", "content": "CUDA的全称是什么？"}],
    tokenize=False,
    add_generation_prompt=True,
)
model.generate([test], sampling_params)

# --- API 定义 ---
# 创建FastAPI应用实例
app = FastAPI(
    title="Simple Inference Server",
    description="A simple API to run a small language model."
)

# 定义API请求的数据模型
class PromptRequest(BaseModel):
    prompt: Union[str, List[str]]

# 定义API响应的数据模型
class PredictResponse(BaseModel):
    response: Union[str, List[str]]
    
# --- API 端点 ---
@app.post("/predict", response_model=PredictResponse)
def predict(request: PromptRequest):
    """
    接收一个prompt，使用加载的模型进行推理，并返回结果。
    """
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in request.prompt
    ]
    outputs = model.generate(prompts, sampling_params)
    return PredictResponse(response=[output.outputs[0].text for output in outputs])


@app.get("/")
def health_check():
    """
    健康检查端点，用于确认服务是否启动成功。
    """
    return {"status": "batch"}