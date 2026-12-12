# LLM archive

A terminal menu for choosing Hugging Face text models and keeping a local copy of each one you select. The catalog on the Hub is larger than a disk, so nothing is downloaded until you select rows and confirm.

The script talks only to `https://huggingface.co`.

## All-In Podcast, episode 300

[Episode 300](https://www.youtube.com/watch?v=6wnC6cTiHW0), "Anthropic Captures Washington, Regulatory Panic, Open Source Targeted, Fed Hikes, Recession Risk," aired December 12, 2026. Jason Calacanis, David Sacks, Chamath Palihapitiya, and David Friedberg spend the middle of the episode on Anthropic's push in Congress and on what happens when the closed models at Anthropic and OpenAI are the ones that will answer.

These are the hosts' comments, not a finding of this project.

Sacks says Dario Amodei has achieved regulatory capture of Washington, and that Anthropic's donor network, think tanks, and former staffers now drive AI policy. He says that network has outspent every other company on influence. Calacanis walks through Amodei's "Pace the Frontier" essay and says Congress is not far behind the company leaders, with donations coming in from the organizations around them. Two bills are the ones they discuss. The TRACE Act, from Representatives Josh Gottheimer and John Moolenaar, would require Hugging Face and GitHub to register anyone who uploads or downloads powerful models, agents, or hacking tools from foreign adversaries, including China. Calacanis calls that an attempt to kill open source with identity checks. The SAFE AI Act, as he describes it, would put a Commerce Department unit over model creation and attach fines he puts from $100,000 to $10 million a day.

Sacks's sharpest line on the draft rules is that Anthropic's frontier line, 10^25 training FLOPs plus a revenue test, is an old bar. He says the point is not to lighten Anthropic's own load. "Their goal is not to reduce the burdens on themselves, it's to sweep in everybody else." He counts five American companies at or near that frontier: Anthropic, OpenAI, Google, xAI, and Meta. Rules written onto developers, rather than onto end users, leave access to the leading models in that handful of companies.

On OpenAI and Anthropic model access, the hosts use two examples. OpenRouter's figures, as Calacanis reads them, had closed models such as ChatGPT and Claude taking about 80 percent of routed tokens at the start of 2025. Two years later the split had flipped, and open-weight models, mostly DeepSeek, Kimi, Qwen, MiniMax, and GLM, took about 80 percent. Spend on open models rose from about 8 percent to about 29 percent. The other example is a Hugging Face breach. The hosts say the closed models from Anthropic and OpenAI refused to help, and Hugging Face defended itself with GLM 5.2, an open model. Sacks treats that as the practical result of gated access: the defender waited on a refusal from the closed providers, then used a weight file anyone could already run. His line on the alternative is, "Open models are the antidote to what I think is the biggest risk of AI, which is concentration of power."

Chamath does not sign all of that. He calls a light identity check reasonable, compares it to buying a large amount of fertilizer, and calls a ban on automated model research unworkable because Congress cannot define it. Friedberg compares open weights to printed text: something that can be copied, so a ban fails and the pressure moves onto data centers instead.

This archive is the local copy of the open checkpoints. The download of a selected original still happens only after you confirm it in the menu.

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

The first launch only starts a clock for newly published models. The next launch lists text models created since that clock. Press `w` to open the list. Press `b` from that list to mark it seen and return to the downloads list.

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
| `v` | Choose the save folder |
| `q` | Quit |

Press Enter at the sort menu to keep the list you are already viewing.

## Sort menu

`o` opens three lists. They are different catalogs. Choosing one does not reorder the others.

### 1. Downloads

Public models tagged `text-generation` on the Hub, most downloaded first. This is the list the script opens on. The page label does not show a final page count, because the Hub catalog keeps going.

### 2. Training FLOPs

Published training compute from the [Epoch AI model table](https://epoch.ai/data/all_ai_models.csv), column `Training compute (FLOP)`, highest first.

The Hub and the weight files do not store this number. A row is kept when Epoch's link points at that repository, or when the organization id plus the model name is the repository id. Language and multimodal rows are used. The figure is matched to a real `text-generation` repo before it is shown. A model with no published figure is left off this list and stays on the downloads list. Parameter count is not used as a stand-in.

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
