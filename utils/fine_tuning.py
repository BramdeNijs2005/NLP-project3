"""
Multi-label emotion classification on GoEmotions with an instruction-tuned LLM.

Adapted from the AG News (single-label, A/B/C/D) example in tutorial 3 NLP. Main differences:
  * Multi-label: the model answers with one or more emotion NAMES (comma-separated)
    instead of a single letter, and the parser returns a list of label ids.
  * Label granularity: the full 28 GoEmotions labels, or the 7 Ekman groups
    (much easier for small models).
  * Evaluation: micro/macro F1, precision, recall, exact-match accuracy, Jaccard,
    and per-label scores instead of plain accuracy.
"""

import argparse
import json
import os
import random

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

from datasets import Dataset
from dataset import get_dataset, make_cross_folds
import textwrap

MODEL_IDS = {
    "llama-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
    "qwen-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen-1.7b": "Qwen/Qwen3-1.7B",
}


def build_instruction(label_names: list) -> str:
    """System prompt. Use the same function in generate.py so training and inference prompts match."""
    return textwrap.dedent("""\
            You label the emotions expressed in a Reddit comment.

            Choose one or more labels from this list, and ONLY from this list:
            neutral - no clear emotion: a factual statement, a question, information, or plain agreement
            admiration - finding something impressive or worthy of respect
            amusement - finding something funny
            anger - strong displeasure or hostility
            annoyance - mild irritation
            approval - agreeing with or accepting something
            caring - concern for someone's wellbeing
            confusion - not understanding something
            curiosity - wanting to know more
            desire - wanting something
            disappointment - sadness that expectations were not met
            disapproval - disagreeing with or rejecting something
            disgust - revulsion
            embarrassment - self-consciousness or shame
            excitement - eager enthusiasm
            fear - being afraid or worried
            gratitude - thankfulness
            grief - deep sorrow over a loss
            joy - happiness
            love - strong affection
            nervousness - anxiety or unease
            optimism - hope about the future
            pride - satisfaction in one's own achievement
            realization - suddenly understanding something
            relief - comfort after stress ends
            remorse - regret for one's own action
            sadness - unhappiness
            surprise - astonishment at something unexpected

            Rules:
            - Many comments express no emotion. If the comment does not clearly express an emotion, answer neutral.
            - Give one label; add a second only if it is clearly present.
            - Answer with the label names only, lowercase, separated by commas.
            - Do not use any word that is not in the list.
            """
    )


class FineTuning:
    def __init__(self, device: str, model_name: str, use_bf16: bool, label_names: list, max_length: int = 256):
        self.device = device
        self.model_name = model_name
        self.use_bf16 = use_bf16 and torch.cuda.is_available()
        self.label_names = label_names
        self.max_length = max_length
        self.instruction = build_instruction(label_names)

        self._load_tokenizer_and_model()

    def _load_tokenizer_and_model(self):
        if self.model_name not in MODEL_IDS:
            raise ValueError(f"Model {self.model_name} not found")
        mid = MODEL_IDS[self.model_name]

        kwargs = {}
        if self.use_bf16:
            kwargs["torch_dtype"] = torch.bfloat16

        self.tokenizer = AutoTokenizer.from_pretrained(mid)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(mid, **kwargs)
        self.model.to(self.device)

    def load_lora_config(self, r: int, lora_alpha: int, lora_dropout: float, target_modules: list, bias: str, task_type: str):
        self.lora_config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias=bias,
            task_type=task_type,
        )

    def load_training_arguments(self, output_dir: str, num_train_epochs: int, per_device_train_batch_size: int,
                                per_device_eval_batch_size: int, learning_rate: float, logging_steps: int,
                                save_strategy: str, report_to: str, eval_steps: int, eval_strategy: str,
                                save_steps: int, seed: int):
        self.training_args = SFTConfig(
            output_dir=output_dir,
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=per_device_train_batch_size,
            per_device_eval_batch_size=per_device_eval_batch_size,
            learning_rate=learning_rate,
            eval_strategy=eval_strategy,
            eval_steps=eval_steps,
            save_strategy=save_strategy,
            save_steps=save_steps,
            logging_steps=logging_steps,
            report_to=report_to,
            bf16=self.use_bf16,
            max_length=self.max_length,
            seed=seed,
            disable_tqdm=False,
            completion_only_loss=True,
        )

    def _to_dataset(self, df) -> Dataset:
        """Turn a dataframe (text + one 0/1 column per emotion) into prompt/completion chat data.

        With prompt/completion data, SFTTrainer applies the chat template itself and only
        computes the loss on the assistant answer, which is what generate.py has to produce.
        """
        texts = df["text"].tolist()
        labels = df[self.label_names].values

        records = []
        for text, row in zip(texts, labels):
            emotions = [name for name, val in zip(self.label_names, row) if val == 1]
            if not emotions:  # should not happen in GoEmotions, but never train on an empty answer
                emotions = ["neutral"]
            records.append({
                "prompt": [
                    {"role": "system", "content": self.instruction},
                    {"role": "user", "content": f"Input: {text}\nAnswer:"},
                ],
                "completion": [
                    {"role": "assistant", "content": ", ".join(emotions)},
                ],
            })
        return Dataset.from_list(records)

    def train(self, training_df, validation_df, fold: int, output_dir: str):
        # Fresh base model for every fold so adapters never stack on each other.
        self._load_tokenizer_and_model()

        fold_dir = f"{output_dir}/{self.model_name}-fold-{fold}"
        os.makedirs(fold_dir, exist_ok=True)
        self.training_args.output_dir = f"{fold_dir}/checkpoints"

        training_dataset = self._to_dataset(training_df)
        validation_dataset = self._to_dataset(validation_df)

        trainer = SFTTrainer(
            model=self.model,
            args=self.training_args,
            train_dataset=training_dataset,
            eval_dataset=validation_dataset,
            processing_class=self.tokenizer,
            peft_config=self.lora_config,  # trainer wraps the model with the LoRA adapter
        )
        trainer.train()

        # Save train/eval losses logged during training
        with open(f"{fold_dir}/trainer_log_history.json", "w") as f:
            json.dump(trainer.state.log_history, f, indent=2)

        # Save the LoRA adapter (path expected by generate.py)
        adapter_dir = f"{fold_dir}/lora-adapter"
        trainer.model.save_pretrained(adapter_dir)
        self.tokenizer.save_pretrained(adapter_dir)

        # Save meta-data with arguments
        meta_data = {
            "train_config": self.training_args.to_dict(),
            "lora_config": self.lora_config.__dict__,
            "model_name": self.model_name,
            "fold": fold,
            "label_names": self.label_names,
            "n_train": len(training_df),
            "n_val": len(validation_df),
        }
        with open(f"{fold_dir}/meta_data.json", "w") as f:
            json.dump(meta_data, f, indent=2, default=str)

        # Free GPU memory before the next fold
        del trainer
        torch.cuda.empty_cache()


if __name__ == "__main__":
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)

    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=None, help="Train a single fold (0-based). Default: all folds")
    parser.add_argument("--folds", type=int, default=5, help="Number of cross-validation folds (keep equal to generate.py)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model_name", type=str, default="qwen-0.5b-instruct", choices=list(MODEL_IDS))
    parser.add_argument("--use_bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output_dir", type=str, default="/home/eilia/nlp1/part3/lora-models")
    parser.add_argument("--seed", type=int, default=0, help="Keep equal to generate.py so the folds are identical")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--per_device_train_batch_size", type=int, default=64)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--logging_steps", type=int, default=100)
    parser.add_argument("--save_strategy", type=str, default="epoch")
    parser.add_argument("--report_to", type=str, default="none")
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--eval_strategy", type=str, default="steps")
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--target_modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    parser.add_argument("--bias", type=str, default="none")
    parser.add_argument("--task_type", type=str, default="CAUSAL_LM")
    args = parser.parse_args()

    random.seed(args.seed)
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # Same data pipeline as generate.py: columns = [text, example_very_unclear, <28 emotions>]
    training_df, validation_df, testing_df = get_dataset()
    label_names = training_df.columns.tolist()[2:]
    folds = make_cross_folds(training_df, args.folds, args.seed)


    ft = FineTuning(device=args.device, model_name=args.model_name, use_bf16=args.use_bf16,
                    label_names=label_names, max_length=args.max_length)
    ft.load_lora_config(r=args.r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                        target_modules=args.target_modules, bias=args.bias, task_type=args.task_type)
    ft.load_training_arguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        learning_rate=args.learning_rate,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        report_to=args.report_to,
        eval_steps=args.eval_steps,
        eval_strategy=args.eval_strategy,
        save_steps=args.save_steps,
        seed=args.seed,
    )

    fold_ids = [args.fold] if args.fold is not None else list(range(len(folds)))
    for fold in fold_ids:
        print(f"=== Fold {fold} ===")
        train_df = training_df.iloc[folds[fold]["train"]].reset_index(drop=True)
        val_df = training_df.iloc[folds[fold]["val"]].reset_index(drop=True)
        ft.train(training_df=train_df.reset_index(drop=True), validation_df=val_df.reset_index(drop=True), fold=fold, output_dir=args.output_dir)