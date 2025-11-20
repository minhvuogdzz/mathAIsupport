# app.py
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
import torch
import gradio as gr

print("🔄 Đang tải Qwen2.5-1.5B-Instruct...")

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

model_name = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quant_config,
    device_map="auto",
    trust_remote_code=True,
)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=512,
    temperature=0.3,
    repetition_penalty=1.1,
    do_sample=True,
    pad_token_id=tokenizer.eos_token_id,
)

def respond(message, history):
    messages = [
        {
            "role": "system",
            "content": (
                "Bạn là gia sư Toán cấp 2. Giải thích từng bước, tiếng Việt, dễ hiểu."
            ),
        }
    ]
    for u, b in history:
        messages.extend([{"role": "user", "content": u}, {"role": "assistant", "content": b}])
    messages.append({"role": "user", "content": message})
    return pipe(messages)[0]["generated_text"][-1]["content"]

demo = gr.ChatInterface(
    respond,
    title="🎓 Gia Sư Toán AI",
    examples=["Giải 2x + 3 = 7", "Tính diện tích hình tròn"],
    theme="soft"
)

demo.launch()