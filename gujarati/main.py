# ===============================
# COMPLETE VLLM PIPELINE (RTX 4060)
# ===============================

import os
import json
import torch
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from tqdm import tqdm

MODEL_NAME = "sarvamai/sarvam-translate"
TARGET_LANG = "Gujarati"
MAX_INPUT_TOKENS = 6000
CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_EVERY = 100  # Save every 100 rows

# -------------------------------
# Helpers
# -------------------------------
def chunk_text(text, tokenizer):
    tokens = tokenizer.encode(text)
    if len(tokens) <= MAX_INPUT_TOKENS:
        return [text]

    chunks = []
    for i in range(0, len(tokens), MAX_INPUT_TOKENS):
        part = tokens[i:i + MAX_INPUT_TOKENS]
        chunks.append(tokenizer.decode(part))
    return chunks


def build_prompt(text):
    return f"""Translate the following text to {TARGET_LANG}.
Keep all symbols like %, $, and LaTeX unchanged.
Do NOT summarize.

Text:
{text}

Translation:"""


def save_checkpoint(data, column_name, index):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    path = os.path.join(CHECKPOINT_DIR, f"{column_name}_{index}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"\n💾 Checkpoint saved at index {index} → {path}")


def load_latest_checkpoint(column_name, total):
    """Returns (list_of_results, start_index)"""
    best_index = 0
    best_data = []

    for i in range(CHECKPOINT_EVERY, total + 1, CHECKPOINT_EVERY):
        path = os.path.join(CHECKPOINT_DIR, f"{column_name}_{i}.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                best_data = json.load(f)
            best_index = i

    if best_index > 0:
        print(f"✅ Resuming {column_name} from index {best_index}")
    return best_data, best_index


def translate_column(texts, column_name, tokenizer, llm, sampling_params):
    total = len(texts)
    results, start = load_latest_checkpoint(column_name, total)

    with tqdm(total=total, initial=start, desc=f"Translating {column_name}", unit="row") as pbar:
        for i in range(start, total):
            text = texts[i]
            chunks = chunk_text(text, tokenizer)
            prompts = [build_prompt(c) for c in chunks]

            outputs = llm.generate(prompts, sampling_params)
            merged = " ".join(o.outputs[0].text.strip() for o in outputs)
            results.append(merged)

            pbar.update(1)

            # Periodic checkpoint
            if (i + 1) % CHECKPOINT_EVERY == 0:
                save_checkpoint(results, column_name, i + 1)

    # Final checkpoint
    save_checkpoint(results, column_name, total)
    return results


# -------------------------------
# Main (spawn-safe)
# -------------------------------
def main():
    print("CUDA available:", torch.cuda.is_available())
    print("GPU:", torch.cuda.get_device_name(0))

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
    )

    llm = LLM(
        model=MODEL_NAME,
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.9,
        max_model_len=8192,
        trust_remote_code=True,
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=4096,
    )

    # -------------------------------
    # Load dataset
    # -------------------------------
    ds = load_dataset("Yourgotoguy/Gujarati_Reasoning_4800")
    data = ds["train"].to_list()

    print("Translating user_input...")
    user_trans = translate_column(
        [x["user_input"] for x in data],
        "user_input",
        tokenizer, llm, sampling_params,
    )

    print("Translating reasoning...")
    reasoning_trans = translate_column(
        [x["reasoning"] for x in data],
        "reasoning",
        tokenizer, llm, sampling_params,
    )

    print("Translating final_response...")
    final_trans = translate_column(
        [x["final_response"] for x in data],
        "final_response",
        tokenizer, llm, sampling_params,
    )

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
    Dataset.from_list(data).save_to_disk("translated_test_50")
    print("Done ✅")


# -------------------------------
# Entry point (REQUIRED for vLLM)
# -------------------------------
if __name__ == "__main__":
    main()