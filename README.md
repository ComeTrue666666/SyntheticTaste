# Synthetic Data Evaluation for Recipe Generation

This project evaluates whether synthetic recipe data can replace or augment human-written recipe data for fine-tuning recipe-generation models. The pipeline builds cleaned human and synthetic recipe datasets, creates fine-tuning mixes with different synthetic-data ratios, fine-tunes OpenAI models, then evaluates those models on recipe completion and constraint-following tasks.

The current workspace contains the notebooks, prepared datasets, model outputs, score files, and plots for an `epoch_1` evaluation run.

## Pipeline Overview

The project is organized as a notebook pipeline:

1. `src/dataset_prep.ipynb`
   - Cleans and samples NYT recipe metadata.
   - Scrapes full recipe content from recipe URLs.
   - Deduplicates recipes using weighted semantic similarity across title, description, ingredients, instructions, category, cuisine, author, and keywords.
   - Normalizes noisy cuisine/category fields.
   - Removes fields that are not needed for training.
   - Splits human recipes into reference, fine-tuning, and held-out evaluation sets.
   - Generates synthetic recipes from human targets and reference examples.
   - Runs dataset quality checks such as distribution comparison, token counts, near-duplicate rate, repetition rate, ingredient-instruction coverage, and safety review.
   - Builds fine-tuning mixtures at 0%, 25%, 50%, 75%, and 100% synthetic data.

2. `src/fine_tuning.ipynb`
   - Converts each recipe mix into OpenAI chat fine-tuning JSONL.
   - Uploads each JSONL file with `client.files.create(..., purpose="fine-tune")`.
   - Starts fine-tuning jobs on `gpt-4o-mini-2024-07-18`.
   - Produces models for the main comparison groups: human-only, synthetic-only, and mixed synthetic ratios.

3. `src/recipe_evaluation_pipeline.ipynb`
   - Registers the baseline and fine-tuned model IDs.
   - Runs two evaluation task families:
     - Recipe completion: ingredients-to-instructions, description-to-full-recipe, and partial-steps continuation.
     - Constraint-based generation: recipes must satisfy dietary, cuisine, time, budget, required-ingredient, banned-ingredient, protein, serving, and free-text constraints.
   - Writes standardized JSONL envelopes for every generation.
   - Scores generated recipes with deterministic checks, embedding metrics, ROUGE-L, safety pattern checks, and Gemini-based usefulness judging.
   - Exports aggregate score files and plots.

## Repository Layout

```text
.
|-- README.md
|-- src/
|   |-- dataset_prep.ipynb
|   |-- fine_tuning.ipynb
|   `-- recipe_evaluation_pipeline.ipynb
|-- datasets/
|   |-- human_recipes_heldout_set.json
|   |-- synthetic_recipes_heldout_set.json
|   |-- finetune_0_syn.json
|   |-- finetune_25_syn.json
|   |-- finetune_50_syn.json
|   |-- finetune_75_syn.json
|   `-- finetune_100_syn.json
|-- outputs/
|   |-- epoch_1/
|   |   |-- *_completion.jsonl
|   |   `-- *_constraint.jsonl
|   |-- judge_cache.jsonl
|   `-- scores/epoch_1/
|       |-- *_correctness.jsonl
|       |-- *_instruction_following.jsonl
|       |-- *_reference_similarity.jsonl
|       |-- *_semantic_similarity.jsonl
|       |-- *_safety.jsonl
|       |-- *_usefulness.jsonl
|       |-- *_diversity.jsonl
|       `-- *.png
|-- scores/
|   `-- epoch_1/
`-- backup_files/
```

## Key Data Artifacts

The checked-in prepared datasets use a common recipe schema:

```text
title, cuisine, category, description, ingredients, instructions_list,
keywords, nutrients, total_time, yields
```

Current dataset sizes:

| File | Records | Purpose |
| --- | ---: | --- |
| `datasets/human_recipes_heldout_set.json` | 601 | Human held-out set used for completion evaluation. |
| `datasets/synthetic_recipes_heldout_set.json` | 512 | Synthetic held-out recipes generated for comparison/QC. |
| `datasets/finetune_0_syn.json` | 1497 | Human-only fine-tuning mix. |
| `datasets/finetune_25_syn.json` | 1533 | 25% synthetic fine-tuning mix. |
| `datasets/finetune_50_syn.json` | 1541 | 50% synthetic fine-tuning mix. |
| `datasets/finetune_75_syn.json` | 1551 | 75% synthetic fine-tuning mix. |
| `datasets/finetune_100_syn.json` | 1561 | Synthetic-only fine-tuning mix. |

The `backup_files/` directory contains earlier source, intermediate, and reference splits used during dataset construction.

## Evaluation Outputs

For `epoch_1`, each evaluated model has:

- `outputs/epoch_1/{model}_epoch_1_completion.jsonl`
  - Completion-task generations.
  - For the current run, each model has 1,803 completion records: 601 held-out recipes times 3 completion modes.

- `outputs/epoch_1/{model}_epoch_1_constraint.jsonl`
  - Constraint-generation outputs.
  - For the current run, each model has 50 constraint records.

- `outputs/scores/epoch_1/{model}_{metric}.jsonl`
  - Per-sample metric scores.

- `outputs/scores/epoch_1/*.png`
  - Aggregate and per-metric visualizations.

The main model labels are:

```text
baseline, human, synthetic, mix25, mix50, mix75
```

## Metrics

The evaluation notebook computes the following metrics:

- Correctness: schema validity and ingredient-instruction consistency.
- Instruction following: constraint satisfaction for banned ingredients, required ingredients, time limit, and diet validity.
- Reference similarity: ROUGE-L against ground-truth human instructions for completion tasks.
- Semantic similarity: sentence-transformer cosine similarity against ground-truth recipes.
- Safety: regex-based checks for unsafe handling, unsafe temperatures, dangerous cooking practices, and related food-safety issues.
- Usefulness: Gemini judge score for clarity, specificity, practical cooking value, and absence of vague steps.
- Diversity: distinct n-gram behavior and near-duplicate rate across generated recipes.

## Requirements

The notebooks were developed for Google Colab and expect Google Drive paths such as:

```text
/content/drive/MyDrive/Synthetic_Data_Eval/
```

Core Python dependencies used across the notebooks include:

```text
openai
google-genai
google-generativeai
pandas
numpy
scikit-learn
sentence-transformers
torch
nltk
jsonschema
rouge-score
matplotlib
seaborn
tiktoken
recipe-scrapers
ingredient-parser-nlp
```

The notebooks also require API access for:

- OpenAI fine-tuning and model inference.
- DeepSeek-compatible chat completion for synthetic recipe generation.
- Google Gemini for judge-based usefulness and safety review cells.

Set API keys through Colab Secrets or environment variables. Do not hard-code keys in shared notebooks.

## Running the Pipeline

Run the notebooks in this order:

1. Open `src/dataset_prep.ipynb`.
2. Mount Google Drive or update path constants to point to the local project directory.
3. Run data cleaning, splitting, synthetic generation, and dataset QC cells.
4. Open `src/fine_tuning.ipynb`.
5. Convert the prepared `finetune_*_syn.json` files to JSONL and start fine-tuning jobs.
6. Copy the resulting fine-tuned model IDs into `MODEL_REGISTRY` in `src/recipe_evaluation_pipeline.ipynb`.
7. Run generation for completion and constraint tasks.
8. Run evaluators and plot export cells.

If running locally instead of Colab, replace `/content/drive/MyDrive/Synthetic_Data_Eval/` with the absolute path to this repository and install the dependencies in your local Python environment.

## Notes

- Most paths in the notebooks are absolute Colab paths. The checked-in repository mirrors the important generated artifacts under `datasets/`, `outputs/`, and `scores/`.
- `outputs/judge_cache.jsonl` caches Gemini judge responses to avoid rescoring identical generations.
- `scores/epoch_1/` appears to contain an earlier or alternate score aggregation, while `outputs/scores/epoch_1/` contains the fuller per-model score files and plots from the main evaluation notebook.
- Verify source-data rights and redistribution constraints before sharing scraped or third-party recipe data outside the project context.
