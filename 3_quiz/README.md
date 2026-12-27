# 3_quiz：知識分層與測驗生成

把每支影片的片段分成 Bloom 六個層次（記憶、理解、應用、分析、評鑑、創造），標上主題，再依層次出四選一的選擇題。

放在專案根目錄的 `3_quiz/`，程式用 `2_search_qa/code/rag.py` 的 Gemini 與金鑰設定（`gemini_key.txt` 或環境變數 `GEMINI_API_KEY`），不需要另外安裝套件。

## 使用方式（在專案根目錄執行）

先用 `1_video/code/pipeline.py` 處理影片，產生 `results/<影片>/chunks.jsonl`。

```powershell
# 1. 只分層（每 15 個片段 1 次 Gemini 呼叫）
python 3_quiz/code/bloom_quiz.py --chunks results\<影片>\chunks.jsonl --classify-only --out results\<影片>

# 2. 看各層次的片段數與主題區間（不呼叫 Gemini）
python 3_quiz/code/bloom_summary.py results\<影片>

# 3. 出題（沿用上一步的分層；約 12 次呼叫）
python 3_quiz/code/bloom_quiz.py --chunks results\<影片>\chunks.jsonl --reuse-levels --out results\<影片> --lang zh
```

常用選項：`--lang en|zh`（題目語言）、`--level <層次> --n 3`（只出某一層）、`--model`（換 Gemini 模型）、`--no-verify`（略過答案檢查）。
沒有加 `--out` 時，結果會寫到 `output/`，請務必為每支影片指定自己的資料夾。

## 輸出（在 `--out` 資料夾）

| 檔案 | 內容 |
|---|---|
| `bloom_levels.json` | 每個片段的層次、主題、信心值與理由 |
| `topics.json` | 主題與時間區間 |
| `quiz.json` | 題目（題幹、四個選項、答案、解釋、來源時間；`extension` 表示影片沒有該層次的片段） |
| `quiz.md` | 方便閱讀的版本 |

## 注意

- 若片段有 `vision_text`（`read_frames.py` 補讀的畫面文字），會一起交給 Gemini。
- 免費額度約每個模型每天 20 次；額度用完會儲存已完成的部分並停止，可用 `--model gemini-3.5-flash` 或隔天再執行。
- 題目由模型產生，使用前請逐題檢查。
- `.gitignore` 目前有 `3_quiz/` 這一行，要上傳到 GitHub 需先刪掉。
