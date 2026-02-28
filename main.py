import torch
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL_NAME = "sarvamai/sarvam-translate"
TARGET_LANG = "Gujarati"

print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))

# -------------------------------
# Load tokenizer
# -------------------------------
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)

# -------------------------------
# Initialize vLLM
# -------------------------------
llm = LLM(
    model=MODEL_NAME,
    dtype="bfloat16",                 
    tensor_parallel_size=1,
    gpu_memory_utilization=0.9,
    max_model_len=8192,
    trust_remote_code=True
)

sampling_params = SamplingParams(
    temperature=0.0,
    max_tokens=4096
)

# -------------------------------
# Chunking (token safe)
# -------------------------------
MAX_INPUT_TOKENS = 6000

def chunk_text(text):
    tokens = tokenizer.encode(text)
    if len(tokens) <= MAX_INPUT_TOKENS:
        return [text]
    chunks = []
    for i in range(0, len(tokens), MAX_INPUT_TOKENS):
        part = tokens[i:i+MAX_INPUT_TOKENS]
        chunks.append(tokenizer.decode(part))
    return chunks

# -------------------------------
# Prompt builder
# -------------------------------
def build_prompt(text):
    return f"""Translate the following text to {TARGET_LANG}.
Keep all symbols like %, $, and LaTeX unchanged.
Do NOT summarize.

Text:
{text}

Translation:"""

# -------------------------------
# Column translation (batched)
# -------------------------------
def translate_column(texts):

    all_outputs = []

    for text in texts:
        chunks = chunk_text(text)
        chunk_prompts = [build_prompt(c) for c in chunks]

        outputs = llm.generate(chunk_prompts, sampling_params)
        merged = " ".join([o.outputs[0].text.strip() for o in outputs])

        all_outputs.append(merged)

    return all_outputs

# -------------------------------
# Load dataset 
# -------------------------------
ds = load_dataset("Yourgotoguy/Gujarati_Reasoning_4800")
data_complete = ds["train"].to_list()
data = ds["train"].to_list()

# -------------------------------
# Translate each column separately
# -------------------------------
print("Translating user_input...")
user_trans = translate_column([x["user_input"] for x in data])

print("Translating reasoning...")
reasoning_trans = translate_column([x["reasoning"] for x in data])

print("Translating final_response...")
final_trans = translate_column([x["final_response"] for x in data])

# -------------------------------
# Attach results
# -------------------------------
for i in range(len(data)):
    data[i]["user_input_gu"] = user_trans[i]
    data[i]["reasoning_gu"] = reasoning_trans[i]
    data[i]["final_response_gu"] = final_trans[i]

# -------------------------------
# Save
# -------------------------------
Dataset.from_list(data).save_to_disk("translated_dataset_gujarati")

print("DONE ✅")

