"""Download the LLMs used in generate.py into the Hugging Face cache.

    sbatch jobs/download_models.job

Models (short name as in generate.py --model_name -> Hugging Face id):
    qwen-0.5b-instruct -> Qwen/Qwen2.5-0.5B-Instruct
    qwen-1.7b -> Qwen/Qwen3-1.7B
    llama-3b-instruct  -> meta-llama/Llama-3.2-3B-Instruct
"""
import argparse
import os

from huggingface_hub import snapshot_download

# Short names as used by generate.py --model_name -> Hugging Face model ids
MODELS = {
    "qwen-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen-1.7b-instruct": "Qwen/Qwen3-1.7B",
    "llama-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
}

# Only the files transformers needs (skips duplicate formats like .gguf / .pth / onnx)
ALLOW = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.tiktoken"]


def main():
    parser = argparse.ArgumentParser(description="Pre-download LLMs into the HF cache")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    args = parser.parse_args()

    print(f"HF_HOME = {os.environ.get('HF_HOME', '(not set: default ~/.cache/huggingface)')}")
    for name in args.models:
        repo_id = MODELS[name]
        print(f"\n== {name}: {repo_id}")
        try:
            path = snapshot_download(repo_id=repo_id, allow_patterns=ALLOW)
            print(f"   ok -> {path}")
        except Exception as err:  # e.g. gated model without login, network error
            print(f"   FAILED: {type(err).__name__}: {err}")
            if "llama" in repo_id.lower():
                print("   -> accept the licence on huggingface.co and run `hf auth login` first")


if __name__ == "__main__":
    main()
