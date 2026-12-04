"""
Multi-label emotion classification on GoEmotions with an instruction-tuned LLM.

Adapted from the AG News (single-label, A/B/C/D) example. Main differences:
  * Multi-label: the model answers with one or more emotion NAMES (comma-separated)
    instead of a single letter, and the parser returns a list of label ids.
  * Label granularity: the full 28 GoEmotions labels, or the 7 Ekman groups
    (much easier for small models).
  * Evaluation: micro/macro F1, precision, recall, exact-match accuracy, Jaccard,
    and per-label scores instead of plain accuracy.
"""
import torch
import pickle
import argparse
import os
import json
import random
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
from peft import PeftModel
from tqdm import tqdm
import re
import textwrap
import pandas as pd
from dataset import get_dataset, make_cross_folds

class Generation:
    def __init__(self, model_name: str, device: str,
                 max_new_tokens: int = 30, use_bf16: bool = True, adapter_path: str = None):

        self.device = device
        self.max_new_tokens = max_new_tokens
        self.adapter_path = adapter_path
        self.use_bf16 = use_bf16
        self.tokenizer, self.model = self._load_tokenizer_and_model(
            model_name, adapter_path=adapter_path
        )
        self.model.eval()

    def _load_tokenizer_and_model(self, model_name: str, adapter_path: str):
        # bf16 halves GPU memory and is faster on an A100 (matters for Llama 3B)
        kwargs = {"dtype": torch.bfloat16} if self.use_bf16 else {}

        if model_name == "llama-3b-instruct":
            mid = "meta-llama/Llama-3.2-3B-Instruct"
        elif model_name == "llama-3b-instruct-ft-lora":
            mid = "meta-llama/Llama-3.2-3B-Instruct"
        elif model_name == "qwen-0.5b-instruct":
            mid = "Qwen/Qwen2.5-0.5B-Instruct"
        elif model_name == "qwen-0.5b-instruct-ft-lora":
            mid = "Qwen/Qwen2.5-0.5B-Instruct"
        elif model_name == "qwen-1.7b":
            mid = "Qwen/Qwen3-1.7B"
        elif model_name == "qwen-1.7b-ft-lora":
            mid = "Qwen/Qwen3-1.7B"
        else:
            raise ValueError(f"Model {model_name} not found")

        if "ft-lora" in model_name:
            adapter_path = self.adapter_path
            base_model = AutoModelForCausalLM.from_pretrained(mid, **kwargs)
            model = PeftModel.from_pretrained(base_model, adapter_path)
            tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        else:
            tokenizer = AutoTokenizer.from_pretrained(mid)
            model = AutoModelForCausalLM.from_pretrained(mid, **kwargs)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        model.to(self.device)
        return tokenizer, model

    def _prompt_ids(self, question: str, instruction: str) -> list:
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": f"Comment: {question}\nLabels:"},
        ]
        # Qwen3 writes a long reasoning trace first unless thinking is switched off
        extra = {"enable_thinking": False} if "Qwen3" in self.tokenizer.name_or_path else {}
        t = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, **extra
        )
        if isinstance(t, torch.Tensor):
            t = t.tolist()
        if hasattr(t, "keys") and "input_ids" in t:   # dict or transformers BatchEncoding
            t = t["input_ids"]
        if len(t) > 0 and isinstance(t[0], list):
            t = t[0]
        return t

    def _inputs(self, question: str, instruction: str) -> torch.Tensor:
        return torch.tensor([self._prompt_ids(question, instruction)], device=self.device)


    def _batch_inputs(self, questions: list, instruction: str):
        input_ids_list = [self._prompt_ids(q, instruction) for q in questions]
        padded = self.tokenizer.pad(
            {"input_ids": input_ids_list},
            padding=True,
            return_tensors="pt",
        )
        return (
            padded["input_ids"].to(self.device),
            padded["attention_mask"].to(self.device),
        )

    def _gen_kw(self):
        return {
            "max_new_tokens": self.max_new_tokens,
            "num_beams": 1,
            "pad_token_id": self.tokenizer.pad_token_id,
            "use_cache": True,
        }

    def _decode_new_tokens(self, outputs: torch.Tensor, input_len: int):
        generated_tokens = outputs[:, input_len:]
        generated_strings = self.tokenizer.batch_decode(
            generated_tokens, skip_special_tokens=True
        )
        return generated_tokens, generated_strings


    def generate_greedy(self, question: str, instruction: str):
        generated_tokens, generated_strings = self.generate_greedy_batch(
            [question], instruction
        )
        return generated_tokens, generated_strings[0]

    def generate_greedy_batch(self, questions: list, instruction: str):
        input_ids, attention_mask = self._batch_inputs(questions, instruction)
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                temperature=0.0,
                top_k=0,
                **self._gen_kw(),
            )
        return self._decode_new_tokens(outputs, input_ids.shape[-1])

    def generate_samples(self, question: str, instruction: str, num_return_sequences: int = 1, seed: int = 42,
                         temperature: float = 1.0, top_p: float = 1.0):
        generated_tokens, generated_strings = self.generate_samples_batch(
            [question],
            instruction,
            num_return_sequences=num_return_sequences,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
        )
        return generated_tokens, generated_strings

    def generate_samples_batch(
        self,
        questions: list,
        instruction: str,
        num_return_sequences: int = 1,
        seed: int = 42,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ):
        torch.manual_seed(seed)
        set_seed(seed)

        input_ids, attention_mask = self._batch_inputs(questions, instruction)
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=num_return_sequences,
                **self._gen_kw(),
            )

        generated_tokens, generated_strings = self._decode_new_tokens(
            outputs, input_ids.shape[-1]
        )
        # Flatten to one string per prompt when num_return_sequences == 1
        if num_return_sequences == 1:
            return generated_tokens, generated_strings

        # Group strings per prompt: [s0_r0, s0_r1, ..., s1_r0, ...]
        grouped = []
        for i in range(len(questions)):
            start = i * num_return_sequences
            grouped.append(generated_strings[start : start + num_return_sequences])
        return generated_tokens, grouped


def parse_generated_string(generated_string: str, label_names: list) -> list:
    """Return the sorted list of label ids mentioned in the output; [] means unparseable."""
    text = generated_string.lower()
    found = set()

    for idx, name in enumerate(label_names):
        if re.search(rf"\b{re.escape(name)}\b", text):
            found.add(idx)
    # "neutral" together with real emotions is contradictory; keep the emotions.
    if "neutral" in label_names and len(found) > 1:
        found.discard(label_names.index("neutral"))
    if len(found)==0:
        found.add(label_names.index("neutral"))
    return sorted(found)



if __name__ == "__main__":

    args = argparse.ArgumentParser()
    args.add_argument("--device", type=str, default="cuda")
    args.add_argument("--model_name", type=str, default="qwen-0.5b-instruct", choices=["qwen-0.5b-instruct", "llama-3b-instruct", "qwen-1.7b", "qwen-0.5b-instruct-ft-lora", "llama-3b-instruct-ft-lora", "qwen-1.7b-ft-lora" ])
    args.add_argument("--instruction_type", type=str, default="few-shot", choices=["0-shot", "few-shot"])
    args.add_argument("--seed", type=int, default=0)
    args.add_argument("--output_path", type=str, default="predictions")
    args.add_argument("--folds", type=int, default=5)
    args.add_argument("--adapter_path", type=str, default=None)
    args.add_argument("--data", type=str, default="goemotions", choices=["goemotions", "dair-emotion"],
                      help="goemotions = evaluate on each fold's held-out part; dair-emotion = out-of-domain tweets")
    args.add_argument("--label_set", type=str, default="goemotions", choices=["goemotions", "dair"],
                      help="goemotions = prompt with all 28 labels; dair = prompt with only the 6 dair-ai/emotion "
                           "labels (sadness, joy, love, anger, fear, surprise), 0-shot only")
    args.add_argument("--ood_csv", type=str, default="../data/ood/dair_emotion_test.csv",
                      help="out-of-domain data in GoEmotions format (made by download_ood.py)")
    args.add_argument("--n_shots", type=int, default=28,
                      help="few-shot: 28 = one random example per label, fewer = that many random training comments")
    args.add_argument("--shuffle_examples", action="store_true",
                      help="few-shot: shuffle the order of the examples (default: label order)")
    args.add_argument("--compare_files", nargs=2, metavar=("ORIGINAL_CSV", "PARAPHRASED_CSV"),
                      help="compare predictions for two CSV files, each containing a text column")

    args = args.parse_args()
    original_model_name = args.model_name.split("-ft")[0]

    def resolve_adapter_path(fold):
        # Base models ignore adapters; only FT LoRA needs a fold-specific path.
        if "ft-lora" not in args.model_name:
            return None
        if args.adapter_path is None:
            raise ValueError("--adapter_path is required when using a fine-tuned LoRA model")
        return f"{args.adapter_path}/{original_model_name}-fold-{fold}/lora-adapter"


    def generate_predictions(gen, data, save_data_dict, fold: int, instruction: str, batch_size: int):
        save_data_dict[fold] = {}
        n = data.shape[0]

        # Pass 1: batched greedy decoding
        for start in tqdm(range(0, n, batch_size), desc=f"fold {fold} greedy"):
            batch = data.iloc[start: start + batch_size]
            sentences = batch['text']
            # Gold labels as lists of label ids per comment, e.g. [3, 27]
            labels = [[i for i, v in enumerate(row) if v == 1] for row in batch[label_names].values]

            _, generated_strings = gen.generate_greedy_batch(sentences, instruction)

            for offset, (sentence, label, generated_string) in enumerate(
                    zip(sentences, labels, generated_strings)
            ):
                idx = start + offset
                save_data_dict[fold][idx] = {
                    "sentence": sentence,
                    "generated_string": generated_string,
                    "predicted_label": parse_labels(generated_string),
                    "label": label,
                }


        # Save the predictions for fold
        with open(os.path.join(args.output_path, f"{args.model_name}_{shot_tag}_{fold}.json"), "w") as f:
            # JSON keys must be strings
            json.dump({str(k): v for k, v in save_data_dict[fold].items()}, f, indent=4)


    def parse_labels(generated_string):
        """GoEmotions label ids in the answer; with --label_set dair only the 6 dair labels count
        (anything else, including the neutral fallback, is dropped, so [] = no valid label)."""
        ids = parse_generated_string(generated_string, label_names)
        if allowed_ids is not None:
            ids = [i for i in ids if i in allowed_ids]
        return ids

    def free_generation(gen):
        # Drop model/tokenizer refs so the next fold can load without OOM.
        if gen is None:
            return
        del gen.model
        del gen.tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    random.seed(args.seed)

    training_df, validation_df, testing_df = get_dataset()
    label_names = training_df.columns.tolist()[2:]
    folds = make_cross_folds(training_df, args.folds, args.seed)

    # Out-of-domain: the same models/prompts/folds, but every fold is evaluated on the
    # out-of-domain texts instead of its held-out GoEmotions comments. Saved in a separate
    # predictions/ood/ folder so in-domain evaluation never picks these files up.
    ood_df = None
    if args.data != "goemotions":
        ood_df = pd.read_csv(args.ood_csv)
        args.output_path = os.path.join(args.output_path, "ood")
        print(f"Out-of-domain data: {args.data}, {len(ood_df)} texts -> {args.output_path}")

    original_model_name = args.model_name.split("-ft")[0]

    os.makedirs(args.output_path, exist_ok=True)
    # Tag in the output filename, so few-shot settings don't overwrite each other,
    # e.g. qwen-0.5b-instruct_few-shot-8-shuffled_0.json
    if args.instruction_type == "few-shot":
        shot_tag = f"few-shot-{args.n_shots}-{'shuffled' if args.shuffle_examples else 'ordered'}"
    else:
        shot_tag = args.instruction_type
    if args.label_set == "dair" and args.instruction_type != "0-shot":
        raise ValueError("--label_set dair only supports 0-shot (the few-shot examples use GoEmotions labels)")
    if args.label_set == "dair":
        shot_tag = f"dair-labels-{shot_tag}"   # e.g. dair-labels-0-shot
    if ood_df is not None:
        shot_tag = f"{args.data}-{shot_tag}"   # e.g. dair-emotion-0-shot / dair-emotion-dair-labels-0-shot

    DAIR_LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
    allowed_ids = [label_names.index(x) for x in DAIR_LABELS] if args.label_set == "dair" else None
    DAIR_INSTRUCTION = textwrap.dedent("""\
        You label the emotion expressed in a short social media post.

        Choose exactly one label from this list, and ONLY from this list:
        sadness - unhappiness or sorrow
        joy - happiness or pleasure
        love - strong affection
        anger - strong displeasure or hostility
        fear - being afraid or worried
        surprise - astonishment at something unexpected

        Rules:
        - Answer with one label name only, lowercase.
        - Do not use any word that is not in the list.
        """)
    if args.compare_files:
        # Compare two text-only CSV files row by row using the same model and prompt.
        original_path, paraphrased_path = args.compare_files
        original_df = pd.read_csv(original_path)
        paraphrased_df = pd.read_csv(paraphrased_path)

        for name, df in [("original", original_df), ("paraphrased", paraphrased_df)]:
            if "text" not in df.columns:
                raise ValueError(f"{name} CSV must contain a 'text' column")

        if len(original_df) != len(paraphrased_df):
            raise ValueError("The two CSV files must contain the same number of rows for row-by-row comparison")

        # Build the same GoEmotions instruction used by the normal evaluation.
        compare_instruction = textwrap.dedent("""\\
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
            """)

        if args.label_set == "dair":
            compare_instruction = DAIR_INSTRUCTION
        elif args.instruction_type == "few-shot":
            rng = random.Random(args.seed)
            if args.n_shots >= len(label_names):
                examples = [
                    training_df[training_df[label].eq(1)].sample(
                        1, random_state=rng.randint(0, 10**6)
                    ).iloc[0]
                    for label in label_names
                ]
            else:
                examples = [
                    row for _, row in training_df.sample(
                        args.n_shots, random_state=rng.randint(0, 10**6)
                    ).iterrows()
                ]
            if args.shuffle_examples:
                rng.shuffle(examples)

            examples_text = "Here are some examples of inputs and outputs:\\n"
            for sample in examples:
                labels = [label for label in label_names if sample[label] == 1]
                examples_text += (
                    f"Comment: {sample['text']}\\n"
                    f"Labels: {', '.join(labels)}\\n\\n"
                )
            compare_instruction += examples_text

        gen = Generation(
            args.model_name,
            device=args.device,
            adapter_path=resolve_adapter_path(0),
        )

        def predict_file(df, description):
            results = []
            texts = df["text"].fillna("").astype(str).tolist()
            for start in tqdm(range(0, len(texts), 64), desc=description):
                batch_texts = texts[start:start + 64]
                _, generated = gen.generate_greedy_batch(batch_texts, compare_instruction)
                for text_value, generated_string in zip(batch_texts, generated):
                    ids = parse_labels(generated_string)
                    results.append({
                        "text": text_value,
                        "generated_string": generated_string,
                        "predicted_label_ids": ids,
                        "predicted_labels": [label_names[i] for i in ids],
                    })
            return results

        print("Generating predictions for original comments...")
        original_results = predict_file(original_df, "original")
        print("Generating predictions for paraphrased comments...")
        paraphrased_results = predict_file(paraphrased_df, "paraphrased")

        comparisons = []
        for i, (original, paraphrased) in enumerate(zip(original_results, paraphrased_results)):
            original_set = set(original["predicted_label_ids"])
            paraphrased_set = set(paraphrased["predicted_label_ids"])
            union = original_set | paraphrased_set
            intersection = original_set & paraphrased_set
            comparisons.append({
                "row": i,
                "original_text": original["text"],
                "paraphrased_text": paraphrased["text"],
                "original_prediction": original["generated_string"],
                "paraphrased_prediction": paraphrased["generated_string"],
                "original_labels": ", ".join(original["predicted_labels"]),
                "paraphrased_labels": ", ".join(paraphrased["predicted_labels"]),
                "exact_match": original_set == paraphrased_set,
                "jaccard_similarity": len(intersection) / len(union) if union else 1.0,
            })

        tag = f"{args.model_name}_{shot_tag}"
        with open(os.path.join(args.output_path, f"{tag}_original.json"), "w") as f:
            json.dump(original_results, f, indent=4)
        with open(os.path.join(args.output_path, f"{tag}_paraphrased.json"), "w") as f:
            json.dump(paraphrased_results, f, indent=4)

        comparison_df = pd.DataFrame(comparisons)
        comparison_path = os.path.join(args.output_path, f"{tag}_comparison.csv")
        comparison_df.to_csv(comparison_path, index=False)

        print("\\nComparison summary")
        print(f"Comments compared: {len(comparison_df)}")
        print(f"Exact label agreement: {comparison_df['exact_match'].mean():.3f}")
        print(f"Mean Jaccard similarity: {comparison_df['jaccard_similarity'].mean():.3f}")
        print(f"Results saved in: {args.output_path}")
        free_generation(gen)
        raise SystemExit(0)


    save_data_dict = {}
    for j, fold in enumerate(folds):
        gen = Generation(
            args.model_name,
            device=args.device,
            adapter_path=resolve_adapter_path(j),
        )
        train_df = training_df.iloc[fold["train"]]
        val_df = training_df.iloc[fold["val"]]


        instruction = textwrap.dedent("""\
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
            """)

        if args.instruction_type == "few-shot":
            # Examples come from this fold's training part only (never from the comments we evaluate)
            rng = random.Random(args.seed + j)
            if args.n_shots >= len(label_names):
                # One random example per label, in label order (admiration ... neutral)
                examples = [train_df[train_df[label].eq(1)].sample(1, random_state=rng.randint(0, 10**6)).iloc[0]
                            for label in label_names]
            else:
                # n random training comments (follows the natural label distribution)
                examples = [row for _, row in train_df.sample(args.n_shots, random_state=rng.randint(0, 10**6)).iterrows()]
            if args.shuffle_examples:
                rng.shuffle(examples)  # same examples, different order

            examples_text = "Here are some examples of inputs and outputs:\n"
            for sample in examples:
                columns_with_1 = [label for label in label_names if sample[label] == 1]
                examples_text += f"Comment: {sample['text']}\nLabels: {', '.join(columns_with_1)}\n\n"

                
            instruction += examples_text

        print(f"Start generating for fold {j}")
        if args.label_set == "dair":
            instruction = DAIR_INSTRUCTION
        eval_df = ood_df if ood_df is not None else val_df
        generate_predictions(gen, eval_df, save_data_dict, j, instruction, 64)
        free_generation(gen)

    # Free the model once, after all folds (inside the loop it deleted the model before fold 1)



