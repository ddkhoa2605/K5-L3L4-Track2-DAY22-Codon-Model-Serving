# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của tôi?

Nhóm: codon (1 người - Đoàn Đăng Khoa - 2A202603766) · Máy: laptop AMD Ryzen 7 6800H, 16 GB RAM, NVIDIA RTX 3050 Laptop 4 GB, Windows 11 · Engine + phiên bản: llama.cpp b12977 (llama-server, bản Vulkan, `GGML_VK_VISIBLE_DEVICES=1` để chỉ dùng RTX 3050)
Model: Qwen3-1.7B (mức 8 GB, vì GPU chỉ có 4 GB VRAM; đề dùng Qwen3-8B) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng llama-server (llama.cpp b12977) với Qwen3-1.7B-Q4_K_M, `-np 2`, và đặt khối system + tool cố định ở đầu prompt. SLO là TTFT p95 ≤ 2 s, ITL ≤ 100 ms. Lượt đo chính cho knee của `-np 2` là 2.86 req/s, nhưng một trong ba lượt chỉ đạt 2.288 req/s, nên khi vận hành tôi chỉ hứa 2.288 req/s. Trong lượt chính, goodput tại knee 2.86 req/s là 2.28 req/s (p95 TTFT 1.39 s), còn ở 2.288 req/s là 2.13 req/s (p95 TTFT 0.95 s).

Q4_K_M qua gate: mean KLD 0.0183, trùng token đầu 90.5 %, task tiếng Việt 20/30 so với 21/30 của BF16, tức sát ngưỡng ở task tiếng Việt. Ngay cả BF16 cũng chỉ đúng 21/30 câu, vì vậy tôi không để model 1.7B tự ra quyết định vận hành.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q4_K_M.gguf | `results/quant.json` |
| Số slot (-np) | 2 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 2.86 (thấp nhất trong 3 lượt: 2.288) | `results/sweep.json`, `sweep_run1.json`, `sweep_repeat.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức trong `servekit/kv.py`: bytes/token = 2 (K và V) × layers × kv_heads × head_dim × số byte mỗi phần tử. Mỗi phần tử f16 tốn 2 byte, q8_0 tốn 34/32 byte.

| Config | layers × kv_heads × head_dim | B/token (f16) | MiB ở 4096 token |
|---|---|---|---|
| Qwen3-1.7B | 28 × 8 × 128 | 114.688 | 448 |
| Qwen3-8B | 36 × 8 × 128 | 147.456 | 576 |
| Qwen3-14B | 40 × 8 × 128 | 163.840 | 640 |

Tôi đối chiếu với dòng `llama_kv_cache: size =` của llama-server (Qwen3-1.7B-Q4_K_M, `-c 4096 -np 1 -v`):

| Kiểu KV | Tính (MiB) | Server (MiB) | Lệch |
|---|---|---|---|
| f16 | 448,00 | 448,00 | 0 % |
| q8_0 | 238,00 | 238,00 | 0 % |

Hai số khớp hoàn toàn vì Qwen3 dùng attention chuẩn (GQA), không có sliding window hay trạng thái cố định như model hybrid. Ở 4096 token, KV q8_0 tiết kiệm 210 MiB. Tôi chưa đo nó ảnh hưởng thế nào tới chất lượng.

## 2 · Thứ tự prompt

Dự đoán viết trước khi đo: A có TTFT trung vị dưới 150 ms vì gần như cả khối system + tool nằm trong cache. B chậm hơn A ít nhất 10 lần (khoảng 1 đến 3 s) vì giờ đổi ở đầu prompt làm mất prefix. `--cache-reuse 256` không cứu được B.

Đo bằng Qwen3-1.7B-Q4_K_M, `-c 8192 -np 1`, 20 lượt mỗi biến thể, sau một lượt warm-up không tính.

| Biến thể | TTFT trung vị (ms) | TTFT min đến max (ms) | `prompt_n` trung vị | `cache_n` trung vị |
|---|---|---|---|---|
| A, reuse 0 | 77 | 76 đến 844 | 42,5 | 2.990 |
| B, reuse 0 | 2348 | 2288 đến 2571 | 3.018,5 | 14 |
| B, reuse 256 | 2312 | 2257 đến 2445 | 3.018,5 | 14 |

Kết quả khớp dự đoán. B chậm hơn A khoảng 30 lần: A chỉ tính lại khoảng 42 token, còn B chỉ khớp được 14 token nên phải tính lại gần như cả prompt. Với `--cache-reuse 256`, `cache_n` của B vẫn là 14, và chênh lệch 36 ms nằm trong dao động giữa các lượt. Theo README, vòng reuse trong b12977 chỉ bỏ qua được token thừa trong cache, không bỏ qua được token mới của prompt.

Ở biến thể A, lượt đầu sau warm-up mất 844 ms dù chỉ tính 40 token, trong khi 19 lượt còn lại mất 76 đến 87 ms. Tôi đoán đây là chi phí một lần của backend nhưng chưa kiểm chứng. Lượt này không ảnh hưởng tới trung vị.

Với `--trim-demo`, prompt mới bỏ đoạn ghi chú ở đầu. Mỗi trường hợp đo một lần:

| reuse | TTFT khi bỏ ghi chú (ms) | `prompt_n` | `cache_n` |
|---|---|---|---|
| 0 | 2451 | 3.000 | 3 |
| 256 | 467 | 1 | 3.002 |

Vậy `--cache-reuse` giúp được khi prompt bị cắt bớt một đoạn (ví dụ cắt lịch sử), còn khi một token ở đầu bị đổi thì không. Trợ lý Vận hành nên để system + tool cố định ở đầu, giờ và câu hỏi ở cuối.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng ghi trong `submission/gate.json` trước khi đo: mean KLD ≤ 0,10; trùng token đầu ≥ 85 %; điểm tiếng Việt tụt không quá 5 điểm % so với BF16. Tôi lấy cùng mức với báo cáo mẫu của GV: chấp nhận lệch phân phối nhỏ, nhưng ở việc thật chỉ được mất tối đa 1 câu trên 30.

Tốc độ đo bằng `llama-bench` (pp512, tg128, lặp 5 lần). KLD đo bằng `llama-perplexity` trên 8 chunk × 512 token, base logits tự tính từ BF16.

| Bản | GiB | tg t/s | pp t/s | mean KLD | top-1 % | VN /30 | Gate |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Q4_K_M | 1.03 | 109.6 ± 0.2 | 1666 ± 8 | 0.0183 | 90.5 | 20 | qua |
| Qwen3-1.7B-Q8_0 | 1.71 | 84.8 ± 0.3 | 1672 ± 39 | 0.0030 | 96.9 | 22 | qua |
| Qwen3-1.7B-BF16 (mốc) | 3.21 | 10.7 ± 0.0 | 728 ± 4 | 0.0000 | 100.0 | 21 | qua |

Quant xuống Q4_K_M chỉ làm decode nhanh hơn: khoảng 29 % so với Q8_0 (84,8 → 109,6 t/s), còn prefill giữ nguyên (1672 → 1666 t/s). Tôi không so tốc độ với BF16 vì bản này không nằm trọn trong 4 GB VRAM (`llama-server` ở `-c 4096` chỉ đưa 16/29 layer lên GPU). Số chậm của nó chủ yếu do tràn bộ nhớ.

Q4_K_M qua cửa 3 sát ngưỡng, kém BF16 1 câu (3,3 điểm). Nó kém Q8_0 2 câu (6,7 điểm), nên nếu lấy Q8_0 làm mốc thì Q4_K_M sẽ trượt. Tôi giữ mốc BF16 như đã ghi trước khi đo. Q8_0 còn hơn BF16 1 câu, cho thấy 30 câu không đủ để phân biệt chênh lệch cỡ này.

Cả ba bản, kể cả BF16, đều yếu ở cùng nhóm câu (quy tắc COD, hàng y tế, cộng khối lượng), mỗi bản sai 8 đến 10 câu trên 30. Gate chỉ cho biết quant không làm model tệ đi nhiều. Nó không cho biết Qwen3-1.7B có đủ tốt cho Trợ lý Vận hành hay không.

Cửa 2 (context dài) chưa đo.

![Quant ladder](../results/quant.svg)

## 4 · Knee

SLO ghi trước khi đo: TTFT p95 ≤ 2 s, ITL ≤ 100 ms. Dự đoán trước khi đo: `-np 4` cho knee cao nhất vì GPU gộp được nhiều request trong một bước decode, đổi lại ITL tăng.

Đo bằng Qwen3-1.7B-Q4_K_M với tải open-loop Poisson, 20 request mỗi mức, cùng seed cho mọi mức. `-c` bằng 4096 × `-np`, mỗi request sinh đúng 32 token, và prefix chung đã được warm-up ở mọi slot. Các mức tải do script tự chọn từ thời gian phục vụ một request. Tôi thêm mức 0.572 để `-np 4` có đủ 4 điểm trước khi script dừng.

Mỗi ô là p95 TTFT (giây), trong ngoặc là ITL p50 (ms). Dấu * là mức hàng chờ đang dài ra.

| Rate (req/s) | `-np 1` | `-np 2` | `-np 4` |
|---|---|---|---|
| 0.572 | 0.76 (12) | 0.68 (14) | 0.58 (33) |
| 1.144 | 0.99 (12) | 0.97 (16) | 0.68 (52) |
| 1.716 | 0.99 (12) | 0.68 (16) | 2.11 (60) |
| 2.288 | 1.37 (12) | 0.95 (18) | 3.45* (62) |
| 2.860 | 2.27 (12) | 1.39 (19) | 4.42* (62) |
| 3.431 | 2.95* (12) | 2.14 (20) | không đo |
| 4.575 | 4.19* (12) | 3.21* (20) | không đo |
| Knee | 2.288 | 2.86 | 1.144 |
| Goodput cao nhất (req/s) | 1.93 | 2.28 | 1.14 |

Tôi đo cùng cấu hình trong ba lượt riêng: lượt chính (`sweep.json`), lượt 1 (`sweep_run1.json`) và lượt lặp (`sweep_repeat.json`, chỉ có `-np 1` và `-np 2`).

| Knee (req/s) | lượt chính | lượt 1 | lượt lặp |
|---|---|---|---|
| `-np 1` | 2.288 | 2.288 | 2.288 |
| `-np 2` | 2.86 | 2.86 | 2.288 |
| `-np 4` | 1.144 | 1.144 | không đo |

Ở lượt lặp, `-np 2` tại 2.860 req/s có p95 2.02 s, chỉ vượt SLO 20 ms. Một lượt đo trước đó, bị bỏ vì máy chuyển sang pin trong lúc đo `-np 4`, cũng cho knee của `-np 2` khoảng 2.3. Vì vậy `-np 2` có thể có knee cao hơn `-np 1`, nhưng chưa chắc.

Tôi vẫn chọn `-np 2`. Ở 2.288 req/s, p95 TTFT của nó là 0.91 đến 0.99 s, so với 1.37 s của `-np 1`, và goodput cao nhất của nó cao hơn trong cả ba lượt. Đổi lại, ITL tăng từ 12 ms lên 14 đến 20 ms, còn xa SLO 100 ms.

Dự đoán của tôi sai: `-np 4` tệ nhất. Ở `-c 16384`, llama-server chỉ đưa được 22/29 layer lên GPU và để 448 MiB KV ở CPU, trong khi `-np 1` và `-np 2` đưa đủ 29/29. ITL tăng lên 33 đến 62 ms và số request xong mỗi giây giảm.

![Knee](../results/sweep.svg)

## Giới hạn

- Model nhỏ hơn đề (Qwen3-1.7B thay vì 8B). Knee, thứ tự các `-np` và điểm tiếng Việt ở đây không suy ra được cho 8B.
- Knee kém ổn định. Mỗi mức chỉ có 20 request, p95 là giá trị thứ 19. Quanh knee, các mức tải cách nhau 20 đến 33 %, nên knee không chính xác hơn mức đó.
- Kết quả `-np 4` phụ thuộc cách chia layer mặc định. Tôi chưa thử ép toàn bộ layer lên GPU hay dùng KV q8_0, cả hai đều có thể làm `-np 4` khá hơn.
- Tải đơn giản: mọi request chung một prefix đã nằm trong cache và chỉ sinh 32 token. Với prefix riêng hoặc câu trả lời dài, knee sẽ thấp hơn.
- Số đo trên laptop phụ thuộc nguồn điện và chế độ GPU. Khi dùng pin, máy này tắt hẳn RTX 3050 và llama.cpp lặng lẽ chạy trên CPU.
- Gate còn hẹp: văn bản KLD nhỏ (8 chunk × 512 token), chỉ có 30 task tiếng Việt, cửa 2 (context dài) chưa đo. Sweep chỉ chạy trên Q4_K_M.
- Môi trường là Windows với bản Vulkan (không phải CUDA), và `GGML_VK_VISIBLE_DEVICES=1` là chỉ số riêng của máy này. Tôi sửa nhỏ `servekit/server.py` (tìm file `.exe`, tắt server), `steps/2_prompt_order.py` và `steps/4_sweep.py` (không ghi đường dẫn đầy đủ vào kết quả). Cách đo không đổi.
