from __future__ import annotations
import argparse, json, re
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from peft import PeftModel
from tqdm import tqdm
import torch
import random # Added for random sampling

# Assuming prompts.py and dataset_prep.py are available and unchanged
from prompts import load_master, load_few_shots, build_prompt
from dataset_prep import load_jsonl, slice_split

def extract_final_json(text: str) -> str:
    """Extracts content between <FINAL JSON> tags. Assumes this is the ONLY
    user-generated content after the prompt has been fed to the model."""
    m = re.search(r"<FINAL JSON>(.*?)</FINAL JSON>", text, flags=re.S)
    if m:
        # Return only the extracted JSON block
        return m.group(1).strip()
    
    # If the tag is not found, attempt to strip the input prompt from the output text.
    return text.strip()

def random_sample(rows: list, sample_percent: float) -> list:
    """Randomly samples the given percentage of rows from the list."""
    if not (0.0 <= sample_percent <= 100.0):
        raise ValueError(f"Invalid sample percentage: {sample_percent}. Must be between 0 and 100.")
    
    # Calculate k: the number of rows to sample
    sample_fraction = sample_percent / 100.0
    k = int(len(rows) * sample_fraction)
    
    # Ensure at least 1 row is sampled if the input is not empty and a sample was requested
    if k == 0 and len(rows) > 0 and sample_fraction > 0:
        k = 1
    
    if k == 0:
        return []

    # Note: Setting a random seed here (e.g., random.seed(42)) would ensure reproducible sampling.
    return random.sample(rows, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True, help="Hugging Face ID or path to the base LLM.")
    ap.add_argument("--lora_path", required=True, help="Path to the trained LoRA adapter directory.")
    ap.add_argument("--data_path", required=True, help="Path to the JSONL file containing evaluation data.")
    ap.add_argument("--test_split", default="0.85:1.0", help="Slice of the data to use (start:end). Only used if --sample_percent is 0.0.")
    ap.add_argument("--sample_percent", type=float, default=0.0, help="Random sample percentage (e.g., 15 for 15%%). 0.0 disables random sampling/uses test_split.") # NEW ARG
    ap.add_argument("--prompt_mode", choices=["zero","few","cot"], default="zero", help="Prompting strategy.")
    ap.add_argument("--master_path", default="prompts/prompt_master.md", help="Path to the system/master prompt.")
    ap.add_argument("--few_shot_path", default="prompts/few_shot_examples.jsonl", help="Path to few-shot examples.")
    ap.add_argument("--cot_wrapper_path", default="prompts/cot_wrapper_de.txt", help="Path to the Chain-of-Thought wrapper (German).")
    ap.add_argument("--temperature", type=float, default=0.1, help="Sampling temperature for generation.")
    ap.add_argument("--top_p", type=float, default=0.9, help="Top-p sampling parameter.")
    ap.add_argument("--max_new_tokens", type=int, default=160, help="Maximum number of tokens to generate.")
    ap.add_argument("--out_path", required=True, help="Path to save the output JSONL predictions.")
    ap.add_argument("--load_in_4bit", action="store_true", help="Load the base model in 4-bit quantization (if used in training).")
    ap.add_argument("--load_in_8bit", action="store_true", help="Load the base model in 8-bit quantization (if used in training).")
    ap.add_argument("--batch_size", type=int, default=1, help="Inference batch size (set to 1 for simplicity and best results with Llama/Mistral).")
    args = ap.parse_args()

    # 1. Load Data and Prompts
    rows = load_jsonl(args.data_path)
    
    if args.sample_percent > 0.0:
        rows = random_sample(rows, args.sample_percent)
        print(f"Randomly sampled {len(rows)} rows ({args.sample_percent}%) from {args.data_path}.")
    else:
        rows = slice_split(rows, args.test_split)
        print(f"Using sliced data ({args.test_split}) from {args.data_path}. Total rows: {len(rows)}")

    master = load_master(args.master_path)
    few = load_few_shots(args.few_shot_path)
    cot_wrapper = Path(args.cot_wrapper_path).read_text(encoding="utf-8").strip()

    # 2. Setup Tokenizer
    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # 3. Setup Model and LoRA
    quantization_config = None
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        quantization_config = BitsAndBytesConfig(load_in_4bit=True)
        print("Loading model with 4-bit quantization.")
    elif args.load_in_8bit:
        print("Loading model with 8-bit quantization.")
    
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        quantization_config=quantization_config,
        device_map="auto"
    )
    
    model = PeftModel.from_pretrained(base, args.lora_path)
    model.eval()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not (args.load_in_4bit or args.load_in_8bit):
        model.to(device)

    # 4. Define Generation Configuration
    generation_config = GenerationConfig(
        do_sample=True,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        bos_token_id=tok.bos_token_id 
    )

    # 5. Inference Loop
    Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
    preds = []

    print(f"Starting inference on {len(rows)} samples...")
    for r in tqdm(rows, desc="Generating predictions"):
        q = r.get("query_raw") or r.get("raw_query")
        ridx = r.get("row_index")
        
        prompt = build_prompt(master, q, args.prompt_mode, few, cot_wrapper)

        # 6. Generate Prediction
        inputs = tok(prompt, return_tensors="pt", truncation=True).to(device)
        
        with torch.no_grad():
            gen_tokens = model.generate(
                **inputs, 
                generation_config=generation_config,
                return_dict_in_generate=True, 
                output_scores=False
            )
        
        generated_text = tok.decode(gen_tokens.sequences[0, inputs.input_ids.shape[1]:], 
                                     skip_special_tokens=True)
        
        final_prediction = generated_text
        if args.prompt_mode == "cot":
            final_prediction = extract_final_json(generated_text)
            
        preds.append({"row_index": ridx, "query_raw": q, "predicted": final_prediction, "model_output_raw": generated_text})

    # 7. Save Results
    with open(args.out_path, "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
