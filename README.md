# Lecture Video RAG: smart search and Bloom-level quizzes for lecture videos (RTX 3080 edition)

Turns English and Chinese lecture videos into a database you can ask questions. Whisper provides the speech text and PaddleOCR provides the slide text. The two are chunked and aligned, converted to vectors and stored in Chroma. When you ask a question, hybrid retrieval finds the matching segments and Gemini writes a short answer with a "video name + timestamp" citation.

The project also labels each segment with a Bloom's Taxonomy level and generates multiple-choice quizzes by level (`bloom_quiz.py`).

## Folder structure

```
rag-video/
├─ README.md, requirements.txt, settings.json, .gitignore
├─ extract.py, ocr_worker.py, build_chunks.py, add_captions.py, build_db.py   process a video
├─ check_gpu.py                checks whether the GPU is used
├─ pipeline.py                 one-click run for a video; logs time and memory; updates the library
├─ build_library.py            merges all videos in results/ into library/
├─ hybrid.py, rag.py           retrieval (BM25 + vector) and the question-answering core
├─ search.py, answer.py        command-line search and question answering
├─ bloom_quiz.py               Bloom-level labelling and multiple-choice quiz generation
├─ bloom_summary.py            prints Bloom level counts and topic ranges saved by bloom_quiz.py (no Gemini call)
├─ export_dataset.py           exports the course data file exports/lecture_dataset.json
├─ summarize_results.py        collects time, memory and chunk counts of all videos into results/summary.csv
├─ tools/          .bat files to double-click
├─ videos/         video files
├─ output/         the video being processed (moved to results/ when done); also quiz.md / quiz.json
├─ results/        one folder per processed video, plus logs/
└─ library/        video library (created automatically by pipeline.py)
```

## File descriptions

| File | Function | Input → Output |
|---|---|---|
| `extract.py` | Takes a screenshot every `interval` seconds, converts speech to text with Whisper, reads on-screen text with PaddleOCR (filters logos and garbage text); `--lang zh` processes Chinese videos | `video.mp4` → `whisper.json`, `ocr.json`, `frames/`, `meta.json` |
| `settings.json` | OCR filtering, Whisper, GPU, preprocessing and chunking parameters, shared by `extract.py` and `build_chunks.py` | — |
| `build_chunks.py` | Cleans, chunks (about 45 seconds) and aligns (pairs speech with slides by time) | `whisper.json`, `ocr.json` → `chunks.jsonl` |
| `add_captions.py` | (Optional) Uses BLIP to describe each chunk's screenshot | `chunks.jsonl` → updated `chunks.jsonl` |
| `build_db.py` | Converts to 1024-dimensional vectors with BGE-M3 and stores them in Chroma | `chunks.jsonl` → `output/chroma_db/` |
| `hybrid.py` | Hybrid retrieval: BM25 keywords + BGE-M3 vectors, merged by RRF | — |
| `search.py` | Shows the 3 most relevant video segments for a question; `--mode vector/bm25/hybrid/compare` | question → segments |
| `rag.py` | Question-answering core `VideoRAG.ask()`: retrieve, filter, Gemini returns JSON, the program builds the citations | question → answer, citations |
| `answer.py` | Command-line question answering; `-q` asks one question, `--video` asks about one video | question → answer and sources |
| `build_library.py` | Merges `results/*/chroma_db` into `library/chroma_db` | → `library/` |
| `bloom_quiz.py` | Labels each chunk with a Bloom level and writes multiple-choice questions per level | `chunks.jsonl` → `bloom_levels.json`, `quiz.json`, `quiz.md` |
| `bloom_summary.py` | Prints, for each folder given, the number of chunks per Bloom level, skipped chunks, mean confidence and topic ranges; does not call Gemini | `bloom_levels.json`, `topics.json` → text |
| `export_dataset.py` | Exports transcripts, slide text and segments for other features | `results/` → `exports/lecture_dataset.json` |
| `summarize_results.py` | Collects each video's length, time per step, OCR calls, chunks and peak RAM / VRAM; `--include-output` also reads the video still in `output/` | `results/*/timings.json` → `results/summary.csv`, `results/summary.md` |
| `.gitignore` | Excludes `venv/`, `output/`, videos, screenshots, databases and key files | — |

Options of `extract.py`:

- `--skip-whisper`: take new screenshots and run OCR again, keeping the old `whisper.json`
- `--ocr-only`: redo OCR only on the existing screenshots

## Technologies used

| Task | Technology | Notes |
|---|---|---|
| Separate audio, take screenshots | FFmpeg | 1 screenshot every `interval` seconds (default 4) |
| Speech to text | faster-whisper (`medium.en`) | float16 on the GPU; `whisper_batch_size` 8 |
| On-screen text recognition | PaddleOCR PP-OCRv4 mobile | CPU with MKL-DNN; confidence ≥ 0.7, at least 4 characters, bottom 6% (logo area) excluded |
| Fewer OCR runs | Pillow | If the frame has barely changed, the previous result is reused |
| Chunking | Python | About 45 seconds (max 180 words), never cuts a sentence, 1-sentence overlap |
| Alignment | Python | Slide text overlapping in time by ≥ 3 seconds is attached to the chunk |
| Image captions (optional) | BLIP (`blip-image-captioning-base`) | Adds picture content that OCR cannot see |
| Embedding | BAAI/bge-m3 | 1024 dimensions, multilingual |
| Vector database | Chroma | Stored with id, text and metadata |
| Keyword retrieval | BM25 (own implementation) | English words and numbers; Chinese uses single characters plus adjacent pairs |
| Hybrid ranking | Reciprocal Rank Fusion (RRF, k=60) | Merges the two result lists by rank |
| Answer and quiz generation | Gemini (`google-genai`), `gemini_model` in `settings.json` (default `gemini-3.5-flash-lite`) | Reads only the retrieved segments |

Text format used for embedding: `Slide: … Visual: … Speech: …`

## Environment

**Local environment (RTX 3080):**

| Item | Setting |
|---|---|
| Operating system | Windows |
| Graphics card | NVIDIA GeForce RTX 3080 (10 GB) |
| Graphics driver | 621.14 |
| CPU | 12 logical cores |
| Python | 3.11.9 (3.11 is recommended; very new versions may not install PaddlePaddle) |
| PyTorch | 2.7.1, CUDA 12.6 build |
| PaddlePaddle / PaddleOCR | 3.2.2 / 3.7.0 (system Python, CPU) |
| Steps that use the GPU | Whisper, BGE-M3 (`venv`) |
| Steps that use the CPU | PaddleOCR |
| FFmpeg | `winget install Gyan.FFmpeg` |

## Installation

Install the CPU packages for OCR in the system Python first, so the OCR worker can run separately from CUDA PyTorch:

```powershell
py -3.11 -m pip install paddlepaddle==3.2.2 paddleocr==3.7.0
```

Create the main environment with `--system-site-packages` so it can call the OCR packages:

```powershell
py -3.11 -m venv --system-site-packages venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

When activation succeeds, the command line starts with `(venv)`. Check the GPU:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The result should contain `True` and `NVIDIA GeForce RTX 3080`. Type `deactivate` to leave the environment.

## Check that the GPU is used

Double-click `tools/check_gpu.bat` (or run `python check_gpu.py`). It runs a real calculation on the graphics card:

| Item | Normal result |
|---|---|
| Graphics card and driver (nvidia-smi) | Card name and memory |
| PyTorch GPU + matrix multiplication | `[OK]`, with how many times faster than the CPU |
| faster-whisper (CTranslate2) | `[OK]` |
| PaddleOCR (system Python) | Version 3.2.x, uses the CPU (by design) |

The result is saved in `results/logs/gpu_check.txt`. When `pipeline.py` processes a video, each step also prints `GPU: used (peak … MB)` or `GPU: not used` and writes it to `timings.json`.

## Run order

**Process one video (simplest):** put the video in `videos/`, open `tools/run_pipeline.bat`, edit the top three lines (video path, name, language `en`/`zh`) and double-click it. Earlier results in `output/` are first moved to `results/<name>/`, and logs are written to `results/logs/`.

**With commands:**

```
python pipeline.py videos/big_data.mp4 --name big_data --lang en
python search.py
python answer.py -q "what is big data?"
```

`pipeline.py` runs the steps below in order and records each step's time and peak RAM / GPU memory in `output/timings.json`. You can also run them by hand:

```
python extract.py videos/big_data.mp4 --lang en
python build_chunks.py big_data
python add_captions.py                  (optional)
python build_db.py
```

If the same name already exists in `results/`, a timestamp is added to the new folder name.

## Chinese videos

Chinese videos need three changes compared with English ones:

1. In `settings.json` set `"whisper_model": "medium"`. The English-only `medium.en` cannot recognise Chinese. Change it back to `medium.en` before processing English videos again (or use `auto`, which picks `small.en` for English and `medium` for Chinese).
2. Add `--lang zh`: `python pipeline.py videos/lecture.mp4 --name lecture --lang zh`. OCR switches to a Chinese-capable model by itself, and Whisper is told to write Traditional Chinese.
3. The first Chinese run downloads the Whisper `medium` model (it took about 3.5 minutes on our connection). Later runs do not.

Tips:

- Type Chinese questions as they are: `python answer.py -q "這堂課在講什麼？" --video <name>`. Do not run `chcp 65001` or change `[Console]::OutputEncoding` first; after we did, the same question once came back as "not covered" in English (probable cause, not proven).
- To read Chinese in a file use `Get-Content output\chunks.jsonl -TotalCount 3 -Encoding UTF8`.
- The answer language follows the question. A question that mixes English and Chinese (for example `encapsulation 封裝`) can be answered in English; ask it mostly in Chinese, or change the language rule in `SYSTEM_PROMPT` of `rag.py`.

## Videos tested so far

Processed on this computer (RTX 3080 10 GB), December 2026, with `settings.json` as above. Totals are `extract` + `build_chunks` + `build_db`.

| Video | Language | Length (min) | Total (s) | Chunks | Peak VRAM (MB) |
|---|---|---|---|---|---|
| test_video | en | 3.0 | 82 | 5 | 3,793 |
| mit_1806_l01 (blackboard) | en | 39.8 | 102 | 65 | 4,378 |
| lecture2 | en | 43.5 | 150 | 65 | 5,123 |
| ntu_cs_12_first50min | zh | 50.0 | 539 (333 without the one-time model download) | 77 | 4,930 |
| mit_prob_l01 (slides) | en | 67.7 | 96 | 97 | 4,188 |
| ntu_zhuangzi_01 | zh | 69.2 | 262 | 120 | 4,976 |

- Peak memory did not grow with length: VRAM 3.8 to 5.1 GB and RAM below 2.8 GB from 3 to 69 minutes.
- Whisper ran 70 to 90 times faster than real time on videos longer than 39 minutes.
- Total time depends mostly on how often the screen changes (OCR calls: 35 for mit_prob_l01, 307 for lecture2, 521 for ntu_zhuangzi_01), not on the length.
- Run `python summarize_results.py` to rebuild this table (with RAM, OCR and Whisper times) from your own `results/` folder.
- Answers looked reasonable on all six videos, but only the `ntu_cs_12` times were compared with a reference list; the other timestamps still need a person to listen. See the test report for details.

## Before using answer.py

Get an API key at https://aistudio.google.com/apikey and put it **alone on the first line** of `gemini_key.txt` in the project folder (create it with Notepad; it is listed in `.gitignore`). Or use an environment variable:

```
set GEMINI_API_KEY=your_key
```

```
python answer.py -q "what is big data?"            # ask across all videos in the library
python answer.py -q "what is mapreduce?" --video big_data
```

The question goes after `-q`. The answer language follows the question: English question → English answer, Chinese question → Traditional Chinese. The model name comes from `gemini_model` in `settings.json` (the `GEMINI_MODEL` environment variable is not used).

**Never write the key into the code, a screenshot, or GitHub.** If a key leaks, delete it in Google AI Studio and create a new one. Check `git status` before every commit to make sure `gemini_key.txt` is not included.

## Bloom-level quiz (bloom_quiz.py)

Labels every chunk with a Bloom level (Remember, Understand, Apply, Analyze, Evaluate, Create) and writes four-option multiple-choice questions for each level.

```
python bloom_quiz.py --chunks results\big_data\chunks.jsonl --classify-only      # only the level of each chunk
python bloom_quiz.py --chunks results\big_data\chunks.jsonl --n 2                # 2 questions for every level
python bloom_quiz.py --chunks results\big_data\chunks.jsonl --level apply --n 3  # one level only (merged into quiz.json)
python bloom_quiz.py --chunks results\big_data\chunks.jsonl --lang zh            # questions in Traditional Chinese
python bloom_quiz.py --chunks results\big_data\chunks.jsonl --reuse-levels       # reuse bloom_levels.json (saves one Gemini call)
python bloom_quiz.py --chunks results\big_data\chunks.jsonl --model gemini-3.5-flash
python bloom_quiz.py --chunks results\big_data\chunks.jsonl --no-verify          # skip the answer check
```

To keep the files of each video in its own folder, give `--out`, then print a summary:

```
python bloom_quiz.py --chunks results\mit_prob_l01\chunks.jsonl --classify-only --out results\mit_prob_l01
python bloom_quiz.py --chunks results\mit_prob_l01\chunks.jsonl --reuse-levels --out results\mit_prob_l01 --lang en
python bloom_summary.py results\mit_prob_l01 results\mit_1806_l01
```

If `--chunks` is left out, `output\chunks.jsonl` is used.

How it works:

1. **Label:** Gemini gives each chunk one level, a confidence score and a reason. Intros, outros and subscribe requests are skipped. If the speech text is repeated garbage, the slide text is used.
2. **Write questions:** for a level, the matching chunks are used with a fixed question style (Remember: a stated fact; Understand: the correct explanation; Apply: a new situation; Analyze: differences and relations; Evaluate: which statement is correct and why; Create: which plan fits a goal). If the video has no chunk of that level, the chunks of the nearest levels are used and the questions are marked **extension** (the video has nothing at that level).
3. **Answer check:** Gemini answers each question without seeing the key; a question with a different answer, or no support in the chunks, is dropped. The options are then shuffled.

Output in `output\` (or the folder given with `--out`): `bloom_levels.json` (level, confidence and reason per chunk), `topics.json` (topic ranges), `quiz.json` (questions) and `quiz.md` (readable, with answers, explanations and source times). Files are saved after every level. Copy `quiz.md` elsewhere before the next run, because a new full run overwrites it.

Notes:

- The levels and questions are generated by a model. **Read every question before using it.** In our review of 12 questions per run, 7 to 9 were usable; weak ones were mostly Apply and Create questions that only asked for a name or number in the video. The answer check cannot tell if a question is good or really at that level.
- The free tier of Gemini allows about 20 requests per model per day. Labelling needs 1 request per 15 chunks (5 to 7 for the videos below) and each level needs 2 more (generate and check), so a full quiz is about 12 requests. When the quota runs out, the program saves what it has and stops; run the missing levels later with `--level <name> --reuse-levels`, or use another `--model`. The quota resets daily.
- Speech recognition and OCR errors can produce wrong questions. Check numbers and names against the video.

## Settings used on this computer (RTX 3080)

| Setting | Value | Reason |
|---|---|---|
| `interval` | `4` | 3 is slowest; 5 misses slides; 4 keeps all slides and is about 17% faster in `extract` |
| `whisper_model` | `medium.en` | `small.en` made garbled words and a wrong MapReduce answer; `medium.en` costs about 3 s more and 2 GB more GPU memory |
| `whisper_batch_size` | `8` | 16 was not faster (Whisper is only 5 to 9 s of the run) |
| `ocr_mkldnn` | `true` | 8-screenshot test: 22.8 s → 12.5 s (resize 960) → 3.0 s (MKL-DNN); text 98.9% the same |
| `ocr_gpu` | `false` | Paddle GPU conflicts with PyTorch on Windows (see below) |
| others | unchanged | `ocr_max_side` 960, `ocr_workers` 1, `rerank` false, `search_mode` hybrid |

Measured on `big_data.mp4` (311.8 s), single runs: `extract` 46 to 50 s, `build_db` about 13.5 s, whole pipeline about 65 s.

## OCR speed-up

Settings of `ocr_worker.py` (in `settings.json`):

| Setting | Default | Effect |
|---|---|---|
| `ocr_workers` | `1` | Number of OCR processes; with MKL-DNN on, 1 is fastest in our tests |
| `ocr_mkldnn` | `true` | CPU acceleration (MKL-DNN/oneDNN); if it errors it turns itself off. **paddlepaddle 3.3.x has a bug that prevents turning it on, so use 3.2.2** |
| `ocr_max_side` | `960` | Shrinks the long side of the image to within 960 pixels before text detection; `0` = no shrinking |
| `ocr_gpu` | `false` | Keep `false` on this computer |
| `interval` | `4` | Screenshot every this many seconds |
| `ocr_adaptive` | `true` | Samples more slowly when the slide does not change; binary search finds the change |
| `adaptive_after`, `adaptive_max_stride` | `2`, `4` | After 2 identical results the step grows, up to one OCR per 4 frames |
| `slide_match` | `tokens` | How to decide whether it is the same slide (`tokens` = shared words; `strict` = whole-text similarity ≥ 85%) |
| `slide_match_threshold` | `0.5` | Shared words ÷ words of the shorter frame ≥ this value means the same slide |
| `overlay_filter`, `overlay_min_ratio` | `true`, `0.3` | Removes watermarks and fixed footers that repeat at the same place in many frames |

To test which setting is fastest (`output/frames/` must exist first):

```powershell
py -3.11 ocr_worker.py --benchmark 8
```

**Why OCR does not use the GPU:** Paddle GPU and PyTorch both need `cudnn_engines_precompiled64_9.dll` on Windows, and the files conflict (`WinError 127`). The chain is `paddleocr → paddlex → modelscope → import torch`. OCR is only about 25 s of a 65 s run, so we keep it on the CPU. If you try Paddle GPU anyway and it breaks, reinstall the CPU build with `py -3.11 -m pip install --force-reinstall --no-deps paddlepaddle==3.2.2`.

## Hybrid search

Vector retrieval understands meaning but is weak on exact words (function names, numbers, rare terms); BM25 is the opposite. `hybrid.py` runs both, takes the top `candidates` of each and merges them with RRF:

```
RRF score = vector_weight / (rrf_k + vector rank) + bm25_weight / (rrf_k + BM25 rank)
```

- The BM25 text is read from the Chroma database, so you do not need to run `build_db.py` again.
- A segment is kept if the vector distance ≤ `max_distance` **or** the BM25 score ≥ `min_bm25`.
- Adjust in `settings.json`: `search_mode` (`hybrid` / `vector` / `bm25`), `candidates`, `rrf_k`, `vector_weight`, `bm25_weight`, `bm25_k1`, `bm25_b`, `min_bm25`.
- Compare the three methods: `python search.py --mode compare`
- With `opencc-python-reimplemented` installed, BM25 treats Simplified and Traditional characters as the same.
- Re-ranking (`rerank: true`, `BAAI/bge-reranker-v2-m3`) is off by default. It adds a few seconds per question.
- **Video library:** `pipeline.py` runs `build_library.py` automatically. `search.py` and `answer.py` read `library/chroma_db`. Use `--video` to search some videos only, or `--db results/<video>/chroma_db` for a single video.

**Keep one result folder per video in `results/`.** `build_library.py` merges every folder, so running the same video several times makes duplicate segments in the answers. Move test runs out of `results/` (for example into `results_old/`) and run `python build_library.py` again.

## Question-answering flow (rag.py)

1. Hybrid retrieval gets the top 5 segments (`answer_top_k`).
2. Irrelevant segments are filtered out; if all are irrelevant, it answers "not found in the video" without calling Gemini.
3. Gemini reads only these segments and returns JSON: `found`, `answer`, `used_parts`.
4. The program turns `used_parts` into "video name + time" citations, so the model cannot invent times.
5. On 429 / 500 / 503 the Gemini call waits and retries.

## Common problems

| Problem | What to do |
|---|---|
| PowerShell blocks `Activate.ps1` | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again |
| `PermissionError ... gemini_key.txt` | The key path is a folder or locked; delete it and create a plain file with Notepad |
| `IndexError: list index out of range` when reading the key | `gemini_key.txt` is empty; paste the key on line 1 |
| `400 API key not valid` | Wrong or old key; create a new one in Google AI Studio |
| `429 RESOURCE_EXHAUSTED` | Free quota used up; wait, or use another `--model`, or enable billing |
| `answer.py: unrecognized arguments` | Put the question after `-q` |
| `FileNotFoundError ... chunks.jsonl` | Wrong folder name; list them with `dir results\*\chunks.jsonl` |
| `WinError 127` in OCR | Paddle GPU is installed; reinstall the CPU build (see "OCR speed-up") |
| Notice about `HF_TOKEN` | Only a download-limit notice, not an error |
| Chinese video gives English-looking or empty speech text | `whisper_model` is still `medium.en`; set it to `medium` (see "Chinese videos") |
| Closed the terminal during `pipeline.py` | The run stopped and `output/` is incomplete: move it away (`move output results_old\output_incomplete`) and run again |
| Two folders in `results/` for the same video | `build_library.py` merges both; keep one folder per video and move the other to `results_old/` |

Results on three videos (labelling only, `--classify-only`):

| Video | Chunks (skipped) | Remember | Understand | Apply | Analyze | Evaluate | Create | Topic ranges |
|---|---|---|---|---|---|---|---|---|
| mit_1806_l01 | 65 (2) | 1 | 36 | 18 | 8 | 0 | 0 | 8 |
| ntu_cs_12_first50min | 77 (1) | 5 | 66 | 4 | 0 | 1 | 0 | 16 |
| mit_prob_l01 | 97 (0) | 1 | 72 | 19 | 5 | 0 | 0 | 14 |

Quiz runs: `mit_prob_l01` gave 10 questions the first time (none for Create) and 12 when run again; `ntu_cs_12_first50min` (`--lang zh`) gave 12, 4 of them extension questions (Analyze and Create).

## Notes

- Videos, and the screenshots and databases in `output/` and `results/`, are not in the repository; generate them by running the programs.
- After changing `extract.py` or `build_chunks.py`, run all later steps again.

## Current limitations

- Neither OCR nor BLIP can tell "which number belongs to which icon".
- Chunk length and distance thresholds have not been compared systematically.
- With many videos in one library, videos on similar topics can take answers from each other; on a website, choosing the course first is recommended.
- BM25 does no stemming, so `indentation` and `indented` are different words.
- The watermark filter needs at least 20 frames that contain text, so very short videos are not filtered.
- On a blackboard lecture OCR reads handwriting as nonsense that is stored with the chunk; the content then comes from speech only.
- Text that is on every slide (a lab name, a banner) ends up in every chunk; add it to `bad_words` (lowercase) in `settings.json`.
- A slide title can mislead an answer (a title saying "1 minute" on a 3-minute video produced "a one-minute tutorial").
- "What is this lecture about" on a long video is built from only 3 to 5 chunks, not from the whole lecture.
- Speech recognition error rates (WER/CER) were not measured; no reference subtitles were used.
- Bloom levels and quiz questions come from a model; Apply, Analyze and Create questions are often easier than their label. In `ntu_cs_12_first50min` the only Evaluate chunk gave two nearly identical goto questions, and one Create question had two defensible options.
