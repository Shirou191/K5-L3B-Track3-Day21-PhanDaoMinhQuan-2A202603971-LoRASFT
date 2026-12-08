# LAB 21 · Báo cáo (1 trang)

Nhóm: Phan Đào Minh Quân (cá nhân) · Máy: Kaggle GPU T4 (train + bước 3, 4); mask audit chạy trên laptop RTX 3050 4GB · Adapter: live do nhóm train (trên Kaggle)
Đường: LogiX · Model: Qwen/Qwen3-0.6B
Repo: K5-L3B-Track3-Day21-PhanDaoMinhQuan-2A202603971-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: adapter https://huggingface.co/pdmquan/n21-lora-qwen3-0.6b · GGUF Q4_K_M https://huggingface.co/pdmquan/n21-lora-qwen3-0.6b/blob/main/n21-Q4_K_M.gguf (bản f16/Q8_0 không upload, chỉ có trong Output Kaggle) · Công cụ AI đã dùng: Claude Code (Claude Opus 5.5): dựng môi trường, notebook Kaggle, soạn nháp báo cáo từ `results/`

## 1 · Mask audit
Chỉ 37/1194 token (3.1%) mang loss: đúng một khối `<tool_call>…</tool_call><|im_end|>` của quyết định cuối trong dòng. System prompt, luật, schema, câu user, các tool call trước đó và mọi `<tool_response>` chỉ là context, vì tool result là lời của database chứ không phải của model, train lên nó là dạy model tự bịa observation. Mode `everything` sẽ đặt loss lên cả 1194 token, pha loãng tín hiệu quyết định khoảng 30 lần.

## 2 · Train
Config: r=16, α=32, dropout 0.05, target all-linear, lr 2e-4 (cosine, warmup 10), 1 epoch, effective batch 8, fp16 trên T4 · rows: 1040 (1058 trajectory → 782 sau lọc verdict → 727 sau khử trùng → 1040 dòng quyết định, chỉ task train; split theo `task_id`, script assert không có task dev nào lọt vào) · 10.1M tham số train (1.67%) · 130 step · thời gian: 13.5 phút.
Loss giảm từ 0.65 (step 5) xuống 0.003–0.005 (step 120–130): model gần như thuộc lòng 34k token supervised. Loss thấp chỉ nói model chép lại được dữ liệu train, không nói nó gọi tool đúng trên task chưa thấy, nên kết luận phải dựa vào pass^k trên dev ở §3.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3)

60 task dev mỗi contract, temperature 0.7, cùng `task_ids` cho mọi run (kiểm bằng `assert` và `verify.py`).

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | few (4 ví dụ; zero chỉ được 0.07) | 0.27 | 13283 |
| adapted | zero | 0.88 | 3600 |
| regression: contract còn lại (sql, cùng prompt few) | base → adapted | 0.17 → 0.28 | |

Kết luận: trên contract A (tool-call), adapter prompt zero thắng prompt tốt nhất của base rất rõ: pass^3 0.27 → 0.88 (pass^1 0.30 → 0.92), và tốn ít token hơn khoảng 3.7 lần mỗi lượt giải được (prompt few-shot dài 1920 token/call so với 1052, lại hỏng nhiều lượt). Lỗi còn lại của adapter tập trung ở task huỷ lô và đổi xe (`lô chưa bị huỷ` 6, `số xe bị đổi trạng thái = 0` 6). Contract B (SQL, không train) không bị hỏng mà còn tăng 0.17 → 0.28, nhưng phần tăng chủ yếu do format: base hay viết SQL trần không có khối ```` ```sql ```` (58 lượt sai format, format 0.68), adapted gần như luôn bọc đúng (4 lượt, format 0.98). Số lượt "kết quả lệch" không giảm, nên không thể nói adapter làm model viết SQL đúng hơn, chỉ là tuân thủ định dạng tốt hơn.

## 4 · Export
| file | MB | pass^k |
|---|---|---|
| trước export (HF) | — | 0.90 |
| n21-f16.gguf | 1198.2 | 0.87 |
| n21-Q8_0.gguf | 639.4 | 0.87 |
| n21-Q4_K_M.gguf | 396.7 | 0.83 |

(30 task dev đầu, k = 3, cùng task IDs; llama.cpp b12977, `llama-server --jinja`, có gửi `enable_thinking=false`.) Template có nằm trong GGUF (`template_in_gguf: true`) và format vẫn 1.00 ở cả ba file, nên contract không vỡ. f16 và Q8_0 kém HF 1 task (0.90 → 0.87), Q4_K_M kém 2 task (0.83); với 30 task mỗi task là 0.033, nên chênh lệch f16/Q8_0 nằm trong nhiễu lấy mẫu (đổi backend HF → llama.cpp), còn Q4_K_M có thể mất một chút thật.

## 5 · Điều chúng tôi chưa chắc
- Chỉ 60 task dev mỗi contract, k = 3, một seed train, một cấu hình; chưa có khoảng tin cậy. Bằng chứng nhiễu: base·tool·zero chạy hai lần trên Kaggle cho pass^3 0.0833 (lần đầu, bị dừng giữa chừng, không dùng) và 0.0667 (lần dùng trong bảng).
- Base chỉ được thử zero và few (4 ví dụ), chưa thử many-shot (`--many`), nên "prompt tốt nhất" là tốt nhất trong hai mode đã thử.
- Export chỉ đo trên 30/60 task; chênh lệch 1–2 task giữa các file không đủ để xếp hạng chắc chắn.
- Regression SQL dương chủ yếu do format, phép đo không tách được "biết SQL hơn" với "bọc khối sql đúng hơn".
- Train ở fp16 trên T4, eval HF ở fp32 (T4), mask audit trên laptop (bf16 không ảnh hưởng mask). Bonus chỉ làm thí nghiệm `--no-template-kwargs` (§6); chưa làm sweep r × lr, q_proj,v_proj hay train cả hai contract.

## 6 · Bonus: export không gửi `enable_thinking=false` (`--no-template-kwargs`)

Thí nghiệm có kiểm soát (`tools/bonus_template_kwargs.py`): cùng file `n21-Q4_K_M.gguf`, cùng `llama-server --jinja` (b12977, GPU T4 trên Kaggle), cùng 30 task dev, k = 3, temperature 0.7, chỉ khác có gửi `chat_template_kwargs={"enable_thinking": false}` hay không. Số liệu: `results/bonus_template_kwargs.json`, `results/bonus-kwargs-{on,off}.json`.

| | pass^k | pass^1 | format | token sinh / call | tokens / solved |
|---|---|---|---|---|---|
| có gửi (như lúc train) | 0.80 | 0.86 | 1.00 | 33.3 | 3313 |
| không gửi | 0.23 | 0.43 | 0.96 | 131.8 | 5229 |

Không gửi kwargs thì template trong GGUF quay về mặc định của Qwen3 là **thinking mode**: model viết một đoạn suy luận dài trong `<think>` (llama-server tách ra thành `reasoning_content`) trước khi gọi tool. Nhưng adapter được train trên prompt có khối `<think>

</think>` rỗng (mask audit §1), nên prompt lúc inference không còn là prefix của text lúc train nữa: đây đúng là lỗi lệch template mà bước 1 cảnh báo. Hậu quả đo được: pass^3 giảm 0.80 → 0.23; lỗi số một là "không có câu trả lời cuối" (35 lượt), vì đoạn suy luận ăn hết ngân sách 160 token mỗi lượt (`finish_reason: length`, ví dụ task A-0021 trong probe) và lượt đó không có tool call lẫn câu trả lời; 20/90 episode dừng ngay lượt đầu. Ngoài ra có lỗi gọi trùng hành động (`số tin nhắn = 2, cần 1`: 6 lượt). Token sinh mỗi call tăng khoảng 4 lần (33 → 132), thời gian chạy gần gấp đôi (885 s → 1644 s). Kết luận: chat template và các switch của nó (`enable_thinking`) là một phần của contract, phải giống hệt lúc train; file GGUF mang template riêng nên phải đo lại sau export, không thể giả định.

Giới hạn: ngân sách 160 token/lượt là mặc định của harness; với ngân sách lớn hơn, thinking mode có thể bớt lỗi cắt ngang nhưng tốn token hơn nữa. Lần chạy "có gửi" ở đây được 0.80, còn ở §4 là 0.83 (cùng file, một lần khác trên Kaggle): chênh 1 task, nằm trong nhiễu lấy mẫu; khoảng cách 0.57 giữa hai điều kiện lớn hơn nhiễu này rất nhiều.

