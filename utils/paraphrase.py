import time
import argparse
import json
import os
import random

import nltk
import pandas as pd
import torch

from nltk.tokenize import sent_tokenize
from transformers import AutoTokenizer, T5ForConditionalGeneration

from dataset import get_dataset, make_cross_folds


# Prefer project NLTK data
_NLTK_DATA = os.environ.get("NLTK_DATA")
if _NLTK_DATA and _NLTK_DATA not in nltk.data.path:
    nltk.data.path.insert(0, _NLTK_DATA)


class DipperParaphraser:
    def __init__(
        self,
        model="kalpeshk2011/dipper-paraphraser-xxl",
        verbose=True
    ):
        time1 = time.time()

        self.tokenizer = AutoTokenizer.from_pretrained(
            "google/t5-v1_1-xxl",
            use_fast=False
        )

        self.model = T5ForConditionalGeneration.from_pretrained(
            model,
            device_map="auto",
            dtype=torch.float16
        )

        self.model.eval()

        if verbose:
            print(f"{model} loaded in {time.time() - time1:.2f} seconds")

    def paraphrase(
        self,
        input_text,
        lex_diversity,
        order_diversity,
        prefix="",
        sent_interval=3,
        **kwargs
    ):
        assert lex_diversity in [0, 20, 40, 60, 80, 100]
        assert order_diversity in [0, 20, 40, 60, 80, 100]

        lex_code = 100 - lex_diversity
        order_code = 100 - order_diversity

        input_text = " ".join(input_text.split())
        try:
            sentences = sent_tokenize(input_text)
        except LookupError:
            # NLTK punkt data not available (e.g. compute node without internet):
            # GoEmotions comments are short, so treat the whole comment as one window.
            sentences = [input_text]

        prefix = " ".join(prefix.replace("\n", " ").split())
        output_text = ""

        for sent_idx in range(0, len(sentences), sent_interval):

            curr_sent_window = " ".join(
                sentences[sent_idx:sent_idx + sent_interval]
            )

            final_input_text = (
                f"lexical = {lex_code}, "
                f"order = {order_code}"
            )

            if prefix:
                final_input_text += f" {prefix}"

            final_input_text += f" <sent> {curr_sent_window} </sent>"

            final_input = self.tokenizer(
                [final_input_text],
                return_tensors="pt"
            )

            # Respect device_map="auto"
            input_device = self.model.get_input_embeddings().weight.device

            final_input = {
                k: v.to(input_device)
                for k, v in final_input.items()
            }

            with torch.inference_mode():
                outputs = self.model.generate(
                    **final_input,
                    **kwargs
                )

            outputs = self.tokenizer.batch_decode(
                outputs,
                skip_special_tokens=True
            )

            prefix += " " + outputs[0]
            output_text += " " + outputs[0]

        return output_text.strip()


def generate_paraphrases(args):

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load the same dataset and folds as fine_tuning.py
    training_df, validation_df, testing_df = get_dataset()

    label_names = training_df.columns.tolist()[2:]

    folds = make_cross_folds(
        training_df,
        args.folds,
        args.seed
    )

    if args.fold < 0 or args.fold >= len(folds):
        raise ValueError(f"Invalid fold: {args.fold}")

    fold = folds[args.fold]

    # Select the requested part of the fold
    split_key = "val" if args.split == "validation" else "train"

    data_df = training_df.iloc[
        fold[split_key]
    ].reset_index(drop=True)

    print(f"Fold: {args.fold}")
    print(f"Split: {args.split}")
    print(f"Dataset size: {len(data_df)}")
    print(f"Number of emotion labels: {len(label_names)}")

    # Initialize DIPPER
    dp = DipperParaphraser()

    # Sample examples for each emotion.
    # A comment can have multiple labels, so we collect unique indices.
    sampled_indices = {}

    for label in label_names:

        idx_class = data_df.index[
            data_df[label] == 1
        ].tolist()

        n_samples = min(
            args.num_samples_per_class,
            len(idx_class)
        )

        sampled = random.sample(
            idx_class,
            n_samples
        )

        for idx in sampled:
            if idx not in sampled_indices:
                sampled_indices[idx] = set()

            sampled_indices[idx].add(label)

        print(
            f"{label}: selected {n_samples}/{len(idx_class)} examples"
        )

    print(f"\nUnique comments selected: {len(sampled_indices)}")

    # Generate paraphrases
    paraphrases = []
    paraphrase_rows = []

    for count, (idx, selected_for) in enumerate(
        sampled_indices.items(), start=1
    ):

        row = data_df.iloc[idx]

        sentence = str(row["text"])

        labels = [
            label for label in label_names
            if row[label] == 1
        ]

        # Only pass sampling arguments that are actually set (None breaks some versions)
        gen_kwargs = {"do_sample": args.do_sample, "max_length": args.max_length}
        if args.do_sample:
            if args.top_p is not None:
                gen_kwargs["top_p"] = args.top_p
            if args.top_k is not None:
                gen_kwargs["top_k"] = args.top_k

        paraphrased_text = dp.paraphrase(
            sentence,
            lex_diversity=args.lex_diversity,
            order_diversity=args.order_diversity,
            **gen_kwargs
        )

        # Store all original labels, not just the label
        # for which this example was sampled.
        paraphrases.append({
            "original_text": sentence,
            "paraphrased_text": paraphrased_text,
            "labels": labels,
            "selected_for": sorted(selected_for),
            "original_index": int(idx)
        })

        # Create a dataframe row compatible with fine_tuning.py
        new_row = row.copy()
        new_row["text"] = paraphrased_text

        paraphrase_rows.append(new_row)

        if count % 100 == 0:
            print(
                f"Generated {count}/{len(sampled_indices)} paraphrases"
            )

            save_results(
                args,
                paraphrases,
                paraphrase_rows,
                data_df.columns
            )

    save_results(
        args,
        paraphrases,
        paraphrase_rows,
        data_df.columns
    )

    print("\nParaphrasing completed!")


def save_results(args, paraphrases, paraphrase_rows, columns):

    output_path = os.path.join(
        args.output_path,
        args.paraphrase_model,
        f"fold-{args.fold}",
        args.split
    )

    os.makedirs(output_path, exist_ok=True)

    # Save detailed results for analysis
    with open(
        os.path.join(output_path, "paraphrases.json"),
        "w"
    ) as f:
        json.dump(paraphrases, f, indent=2)

    # Save a dataframe compatible with the fine-tuning pipeline
    paraphrase_df = pd.DataFrame(
        paraphrase_rows,
        columns=columns
    )

    paraphrase_df.to_csv(
        os.path.join(output_path, "paraphrases.csv"),
        index=False
    )

    # Save experiment metadata
    metadata = {
        "paraphrase_model": args.paraphrase_model,
        "fold": args.fold,
        "split": args.split,
        "lex_diversity": args.lex_diversity,
        "order_diversity": args.order_diversity,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_length": args.max_length,
        "do_sample": args.do_sample,
        "num_samples_per_class": args.num_samples_per_class,
        "num_unique_paraphrases": len(paraphrases),
        "seed": args.seed
    }

    with open(
        os.path.join(output_path, "metadata.json"),
        "w"
    ) as f:
        json.dump(metadata, f, indent=2)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--paraphrase_model",
        type=str,
        default="DipperParaphraser"
    )

    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--folds", type=int, default=5)

    parser.add_argument(
        "--split",
        choices=["train", "validation"],
        default="train"
    )

    parser.add_argument(
        "--output_path",
        type=str,
        default="../data/paraphrases"  # run from utils/, like dataset.py (../data)
    )

    parser.add_argument("--lex_diversity", type=int, default=40)
    parser.add_argument("--order_diversity", type=int, default=20)

    parser.add_argument("--top_p", type=float, default=0.75)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=512)

    parser.add_argument(
        "--do_sample",
        action=argparse.BooleanOptionalAction,
        default=True
    )

    parser.add_argument(
        "--num_samples_per_class",
        type=int,
        default=100
    )

    # Must equal the seed used in fine_tuning.py / generate.py (default 0),
    # otherwise make_cross_folds gives different folds and paraphrases leak across folds.
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    if args.paraphrase_model != "DipperParaphraser":
        raise ValueError(
            f"Paraphrase model {args.paraphrase_model} not supported"
        )

    generate_paraphrases(args)