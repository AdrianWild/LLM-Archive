# Calypse

<img src="calypse.jpg" alt="Calypse" width="220">

Calypse is a terminal menu for choosing Hugging Face models and keeping a local copy of each one you select. The catalog on the Hub is larger than a disk, so nothing is downloaded until you select rows and confirm.

It opens on public models labeled `text-generation`. Press `f` to turn other Hub task categories on or off.

The script talks only to `https://huggingface.co`.

## Setup

Python 3.10 or newer, and the Hugging Face Hub library:

```bash
python3 -m pip install -r requirements.txt
python3 download-llms.py
```

Run it in a terminal. The menu reads from the keyboard.

The first launch asks where to save models. It lists the home archive folder, each mounted volume, and an option to type a path. That choice is written to `~/llm-archive/config.json` and reused next time. Press `v` later to pick a different folder.

## What happens at startup

Saved models are compared with the commit now on the Hub. A different commit is marked `update`. The script does not redownload it until you press `u` and confirm.

The first launch only starts a clock for newly published models. The next launch lists models in the selected categories created since that clock. Press `w` to open the list. Press `b` from that list to mark it seen and return to the downloads list.

## Menu

The list shows 15 rows. A row you select is marked `x`. Size is looked up when the page is drawn.

| Key | Action |
|---|---|
| `1,3,5-7` | Toggle those rows |
| `a` | Select every row on the page |
| `c` | Clear the selection |
| `n` / `p` | Next or previous page |
| `/text` | Search. On the downloads list this searches the Hub. On the other lists it filters the rows already loaded |
| `d` | Download the selection, after you answer `y` |
| `u` | Download archived models whose Hub commit changed, after you answer `y` |
| `w` | Models published since the last review |
| `b` | Back to the downloads list. From the new-model list, this also marks that list seen |
| `o` | Open the sort menu |
| `f` | Choose which Hub task categories the downloads list and the new-model scan include |
| `v` | Choose the save folder |
| `q` | Quit |

Press Enter at the sort menu to keep the list you are already viewing.

## Sort menu

`o` opens four lists. They are different catalogs. Choosing one does not reorder the others.

### 1. Downloads

The most-downloaded public models in the categories that are on. The script opens with `text-generation` on. Press `f` to change that. The marks are saved in `~/llm-archive/config.json` and reused next time. At least one category has to stay on.

`f` lists the 10 labels with the most models on the Hub, not every task label. Each model has one label. Turning on several asks the Hub once per label and merges the rows by download count. `Qwen/Qwen4-35B-A3B`, the 16-bit original, is `image-text-to-text`, which is number 5.

| # | Label | What it means |
|---|---|---|
| 1 | `text-generation` | Text in, text out |
| 2 | `text-classification` | Label a piece of text |
| 3 | `text-to-image` | Text in, image out |
| 4 | `reinforcement-learning` | A trained policy |
| 5 | `image-text-to-text` | Image and text in, text out |
| 6 | `automatic-speech-recognition` | Speech in, text out |
| 7 | `token-classification` | Label words inside text |
| 8 | `image-classification` | Label an image |
| 9 | `feature-extraction` | Turn text into vectors |
| 10 | `sentence-similarity` | Compare two sentences |

The page label does not show a final page count, because the Hub catalog keeps going.

The security list and the finance list do not use these categories. The training-FLOP list still keeps repositories labeled `text-generation`.

### 2. Training FLOPs

Published training compute from the [Epoch AI model table](https://epoch.ai/data/all_ai_models.csv), column `Training compute (FLOP)`, highest first.

The Hub and the weight files do not store this number. A row is kept when Epoch's link points at that repository, or when the organization id plus the model name is the repository id. Language and multimodal rows are used. The figure is matched to a real `text-generation` repo before it is shown. A model with no published figure is left off this list and stays on the downloads list. The downloads list does not label that row unknown. Parameter count is not used as a stand-in.

The table is saved at `~/llm-archive/epoch-models.csv` and reused for seven days. The matched index is saved at `~/llm-archive/flops-index.json`.

### 3. Security models

Original checkpoints from seven labs, ordered by the published evidence for reverse engineering and fuzzing. Download count is not the order. This is not a search of the whole Hub. Each row is labeled with the reason it sits where it does:

| Label | Why it is here |
|---|---|
| `fuzz result` | The line has a published fuzz-crash result. `CYBER-FROST-3.8-BF16` is first. The published run used the NVFP4 copy; this list keeps the BF16 original |
| `code result` | The card publishes code and security-quiz numbers. `Cyber-Frost-35B` |
| `coder tune` | A fine-tune of a code model. DeepHat-V1-7B, then the WhiteRabbitNeo Qwen coder checkpoint |
| `card only` | The card names binary and vulnerability work, and the security score is still pending. `RED-SNOW-5.3-FLASH-BF16` |
| `earlier tune` | Older WhiteRabbitNeo checkpoints from the same lab as DeepHat |
| `exam model` | Security-exam and threat-intelligence models: Foundation-Sec, Llama-Primus, Lily, SecGPT. Within Foundation-Sec the order is reasoning, then the later instruct checkpoint, then the earlier instruct checkpoint, then the base |
| `source files` | Antares, which locates the source file for a known vulnerability |

General code models such as the Qwen families stay on the downloads list. A repository is kept here only when its name starts with that lab's line:

| Hub account | Name must start with |
|---|---|
| `fdtn-ai` | `Foundation-Sec-`, `antares-` |
| `Blackfrost-AI` | `CYBER-FROST-`, `Cyber-Frost-`, `RED-SNOW-` |
| `trendmicro-ailab` | `Llama-Primus-` |
| `DeepHat` | `DeepHat-` |
| `WhiteRabbitNeo` | `WhiteRabbitNeo-`, `Llama-3-WhiteRabbitNeo-`, `Llama-3.1-WhiteRabbitNeo-` |
| `segolilylabs` | `Lily-Cybersecurity-` |
| `clouditera` | `secgpt`, `SecGPT` |

A name that contains any of these is left off, even when the prefix matches: `gguf`, `fp8`, `nvfp4`, `fp4`, `awq`, `gptq`, `exl3`, `mlx`, `dflash`, `abliterat`, and the quant tokens `q2_` through `q8_` and `iq1_` through `iq4_`.

So an abliterated GGUF can be the most-downloaded repository on an account and still be absent. The BF16 or other original checkpoint of that line is the row this list is for. Dark-Frost and the derisked models stay off: those cards measure a refusal edit, which is not one of the labels above. The prefixes live in `SECURITY_LINES` at the top of `download-llms.py`.

### 4. Finance models

Original checkpoints ordered by the published evidence for financial text. Download count is not the order. This is not a Hub task category, and it is not a price or trading model.

| Label | Why it is here |
|---|---|
| `exam result` | `SUFE-AIFLM-Lab/Fin-R1`, a fine-tune of `Qwen2.5-7B-Instruct` with published FinQA and ConvFinQA results |
| `published eval` | `Salesforce/Llama-Fin-8b`, finance post-training of `Meta-Llama-3-8B-Instruct`, with the training set and the exam published beside it |
| `card claim` | `OVHaiLLM/Qwen-Open-Finance-R-8B`, then `OVHaiLLM/Llama-Open-Finance-8B`. The cards describe filings, risk, compliance, and sentiment. The Qwen checkpoint keeps its reasoning mode |

`BloombergGPT` has no public weights, so it is absent. FP8 copies of the Open Finance models are absent. FinGPT's published files are LoRA adapters, so they are absent too. The rows live in `FINANCE_MODELS` at the top of `download-llms.py`.

## What a download keeps

One weight format, plus small support files (`.json`, `.txt`, `.md`, `.model`, `.jinja`, at most 30 MiB). Files under `onnx/`, `metal/`, `original/`, `flax/`, `tf/`, and `rust/` are skipped.

1. Root `*.safetensors`, when the repository has them.
2. Otherwise one `.gguf`. The preference order is `Q4_K_M`, `Q4_K_S`, `Q5_K_M`, any name containing `Q4`, then the smallest remaining file. The smallest `mmproj` file is kept with it.
3. Otherwise root `*.bin` files.

Each model is stored in its own folder, `org__name`, at the commit that was current when the size was looked up. Files that are not part of that choice are removed. A download is refused when it would leave less than 40 GiB free.

`manifest.json` and `size-cache.json` are written inside the save folder. They record the saved commit and the file list.

A gated model asks you to accept the license on the Hub and then run `hf auth login`.

## Optional arguments

The menu is the normal way to choose a folder and a list. Three arguments exist:

```bash
python3 download-llms.py --dest /path/to/models
python3 download-llms.py --workers 4
python3 download-llms.py --check-only
```

`--dest` overrides the saved folder for that run. `--check-only` compares saved commits with the Hub and exits before the menu. `--workers` is the number of parallel file downloads (default 4).

## Files that stay on your machine

`config.json`, the Epoch table, the FLOP index, and everything under the save folder are local. `.gitignore` keeps them out of a git commit. Do not publish a token, and do not commit the model weights.
