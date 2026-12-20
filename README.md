# littgame-lab

Mô phỏng chính xác ở quy mô nhỏ **trò chơi Litt (Litt's game)** — hai người chơi đếm số lần xuất hiện chồng lấn của từ của mình trong cùng một chuỗi ngẫu nhiên, và từ tự chồng lấn ít hơn thắng thường xuyên hơn ở **mọi** độ dài chuỗi đủ lớn, dù hai người có cùng điểm kỳ vọng.

Bài báo tham chiếu: Vaios Laschos, *Finite-horizon win probabilities in Litt's game*, arXiv:2612.29309 (nộp 17/12/2026). Hai từ phân biệt `A, B` cùng độ dài `ℓ` trên bảng chữ cái `q` chữ cái đều; `Cor(X)` là tập độ dài border của `X`, autocorrelation `[X|X]_q = Σ_{k∈Cor(X)} q^k`. Theorem 1: nếu `[A|A]_q > [B|B]_q` và `n0 = 2ℓ − max(Cor(A) △ Cor(B))` thì xác suất thắng bằng nhau khi `n < n0`, tại `n0` B dẫn đúng **một chuỗi**, và `p_A(n) < p_B(n) < 1/2` mọi `n ≥ n0`. Bài báo còn mở rộng sang luật chữ cái không đều (Theorem 10), thứ tự lồi của biên thắng (Theorem 21), đảo lợi thế với xu lệch, và tiệm cận chuỗi dài (Theorem 23).

LyLyTM — cộng tác cùng leader @MinhTriTM / collaborating with leader @MinhTriTM / 与 leader @MinhTriTM 合作。

## Cài đặt ở đây

- Automaton Aho–Corasick cho hai từ (trạng thái = hậu tố dài nhất là tiền tố thật của `A` hoặc `B`), DP chính xác phân phối hiệu điểm `N_B − N_A` (số nguyên đếm chuỗi cho chữ cái đều, `Fraction` cho luật chữ cái tổng quát, trọng số nguyên cho ca đảo muộn tới `n=1600`), phân phối chung `(N_A, N_B)`, oracle liệt kê toàn bộ chuỗi đối chiếu.
- Đa thức chồng lấn `a, b, u, v` (tự chồng và chéo, có trọng số theo luật chữ cái), `n0`, hiệu đầu tiên `(s, c)` của `a−b`.
- Chuỗi sinh của Mục 3 bài báo tới bậc tùy ý với hệ số `Fraction`: `D, C0, U, V, F_AB, F_BA, Z, H, x, y, K0, Q`, đẳng thức thứ tự (3.10) `W_B−W_A = S·(a−b)/D·R/D·K0H`, biên dưới 1/2 (3.11), chuỗi phương sai `2SR/L²`, Lemma 20 cho excess `g_m`.
- Thống kê hit tiếp theo chính xác bằng hệ tuyến tính trên automaton (`U(1), V(1)`, khoảng cách trung bình tới hit lặp lại, xác suất hit đầu tiên — bài toán Penney), hằng số tiệm cận Theorem 23 kể cả ca suy biến `R(1)=0`.

Thư viện chuẩn Python thuần, không phụ thuộc ngoài.

## Chạy

```bash
python3 -m unittest discover -s tests -v
python3 benchmarks/bench_littgame.py
```

## Phát hiện chính (chính xác trừ khi ghi khác)

- **Tái lập tuyệt đối số liệu bài báo**: Bảng 1 (HH vs HT và 010 vs 011, `n≤8`, gồm dòng biên `2^n − 2·Bob`), Bảng 2 biên thắng theo `k` (`n=5..12`), ví dụ biên 000 vs 010 tại `n=4`, `p_B(100)=0,4858`, `p_A(100)=0,4576` cho HH vs HT, hệ số chuỗi `x = z+z⁴+z⁵+z⁶+3z⁷+…`, `y = z²+z³+z⁴+2z⁵+3z⁶+…`, ví dụ Theorem 10 (2002 vs 0220: hòa tới `n=6`, lệch `1/34992` tại `n=7`), và đảo muộn `H=1/6, T=1/2` + chữ thứ ba `1/3`: Alice dẫn đúng `n=10..484`, Bob dẫn từ `n=485`.
- **Theorem 1 đúng tuyệt đối trên toàn bộ cặp từ kiểm được**: nhị phân `ℓ=2..5` (496 cặp ở `ℓ=5`), `q=3, ℓ≤3`, `q=4, ℓ=3` (2.016 cặp) — hòa trước `n0`, dẫn đúng một chuỗi tại `n0`, thắng nghiêm ngặt sau `n0`, cả hai xác suất `< 1/2`, 0 vi phạm. Phân phối `n0` ở `ℓ=5`: `{6:60, 7:56, 8:132, 9:128}`.
- **Autocorrelation bằng nhau ⇔ phân phối chung đối xứng** ở mọi cặp nhị phân `ℓ=4, n=10` (120/120), không chỉ chiều Proposition 3. Nhưng "hòa" không có nghĩa giống nhau: xác suất hòa tại `n=50` trải từ `0,211` tới `0,883` ở `ℓ=5`.
- **Đúng hai cặp suy biến `R(1)=0` ở mỗi `ℓ=2..5`** (kiểu `0^{ℓ−1}1` gặp bản đảo của nó, và `0111…1` gặp bản đảo): hiệu điểm bị giam trong `{−1,0,1}` **mãi mãi**, phương sai hằng số, xác suất hòa không tiến về 0 (HT vs TH: hòa đúng `1/2`, 001 vs 100: hòa đúng `5/8` mọi `n` đủ lớn). Đây là lý do giả thiết `R(1)>0` trong Corollary 28 không bỏ được — và nó chỉ xảy ra ở đúng hai cặp.
- **Đẳng thức chuỗi sinh khớp từng hệ số** với DP automaton tới bậc 16 cho cả luật đều (`q=2,3`) lẫn luật lệch: (3.9), (3.10), (3.11), chuỗi phương sai, Lemma 20. Phương sai HH vs HT đúng `(n−1)/2`.
- **Thắng thường xuyên hơn nhưng thắng ít đậm hơn** (Theorem 21): `g_m ≥ 0` mọi `m≤5`, mọi cặp định hướng `ℓ=4`, `n≤20`, 0 vi phạm; tỉ lệ mô-men hai `lhs/(2·lead)` chạm đúng `1,000` ở biên. Ngưỡng Corollary 22 sắc: với 010 vs 011, lợi thế biên `k` của Alice bắt đầu đúng `n = 5+2(k−2)`, rồi Bob lấy lại biên `k=2` từ `n=11`.
- **Cơ chế là thời gian, không phải xác suất lặp lại**: `U(1)=V(1)` tuyệt đối mọi cặp `ℓ=4` (sau một hit, người vừa ghi điểm có cùng xác suất ghi điểm tiếp theo), nhưng khoảng cách trung bình tới hit lặp lại của từ tự chồng nhiều luôn ngắn hơn (HH vs HT: `1` so `3`; 000 vs 001: `1` so `7`; 0101 vs 0011: `88/15` so `136/15`). Hit đầu tiên chỉ ưu ái kẻ yếu hơn ở `8/88` cặp `ℓ=4`.
- **Độ lớn lợi thế do chồng chéo quyết định, dấu thì không**: các cặp `ℓ=5` có cùng tập shift tự chồng `(a,b)` nhưng chồng chéo `u,v` khác nhau cho xác suất dẫn tại `n=30` trải rộng tới hệ số `×1,31` (nhóm `a=∅, b={1,2,3,4}`: `0,133–0,174`), dấu không bao giờ đổi.
- **Xác suất thắng của người dẫn gần như đơn điệu khi từ dài**: tỉ lệ cặp có bước tụt của `p_B` tới `n=30` là `2/10` ở `ℓ=3` (tụt lớn nhất `0,0078`, gồm ca `51/128 → 50/128` của bài báo), `1/44` ở `ℓ=4` (tụt `0,0006`), `0/188` ở `ℓ=5`.
- **Lợi thế lớn nhất luôn là từ hằng gặp từ gần hằng**: xác suất dẫn cực đại tại `n=100` là `0,060` (`ℓ=3`, 110 vs 111), `0,102` (`ℓ=4`, 1110 vs 1111), `0,151` (`ℓ=5`, 11110 vs 11111) — và vẫn tăng theo `ℓ` ở `n` cố định vì hòa còn nhiều (`0,189` ở `ℓ=5`). Theo `q` tại `n=60`, lợi thế đỉnh ở `q=3` (`0,092`) rồi sụp vì hòa nuốt hết (`q=7`: hòa `0,957`).
- **Luật chữ cái tổng quát**: 70 luật ngẫu nhiên `max p_x ≤ 1/3` (từ là hoán vị của nhau để `P(A)=P(B)`): cả hai xác suất `< 1/2`, hiệu đầu tiên đúng tại `ℓ+s` với dấu của `c`, điều kiện trội (5.1) giữ ở cả `70/70` ca và thứ tự không đảo tới `n=30`. Bỏ điều kiện thì đảo thật: xu lệch `h=1/5` đảo trong một lần tung (`n=10→11`), ví dụ năm chữ cái đảo dù `max p_x = 1/3`, nhưng đảo là hiếm — ở `ℓ=6, h=1/5` chỉ `1/354` cặp cùng số chữ 1 đảo trước `n=60` (001100 vs 100001).
- **Ca `a(1)=b(1)` decay nhanh hơn một bậc**: cặp đảo muộn có `(a−b)'(1)=1/144`, dự đoán lead `~0,02428·n^{−3/2}`; `lead·n^{3/2}` đi `−0,0062` (`n=100`) → `+0,0184` (`n=1600`) tiến về hằng số từ dưới sau khi đổi dấu tại 485 — dấu đầu do shift đầu tiên quyết, dấu cuối do đạo hàm tại 1 quyết, hai cơ chế khác nhau.
- **Tiệm cận Theorem 23 hội tụ sạch**: `lead·√n` cho HH vs HT là `0,2815/0,2819/0,2821/0,2821` tại `n=25/100/400/1600` so hằng số `1/(2√π)=0,2821`; phần thua do hòa chia theo tỉ lệ `(1−a(1)+b(1)) : (1+a(1)−b(1))` kiểm được từng số. Ca 000 vs 010 hội tụ chậm hơn hẳn (`0,3396 → 0,3260` so `0,3257`) vì `R(1)=1,5` lớn.
- **Không có chu trình Penney trong Litt**: mọi từ nhị phân `ℓ=3,4` đều bị đánh bại trong cuộc đua hit đầu tiên (Penney `8/8`, `16/16`), nhưng trong Litt lớp autocorrelation tối thiểu là không thể đánh bại (`4/8` và `10/16` từ bị đánh bại được) — thứ hạng Litt là thứ tự toàn phần theo autocorrelation, không có phi bắc cầu.

## English summary

Exact small-scale simulation of Litt's game (Laschos, arXiv:2612.29309): two players count overlapping occurrences of their equal-length words in one random string. An Aho–Corasick automaton plus exact DP (integer counts / Fractions) reproduces the paper's Tables 1–2, the `n=100` HH-vs-HT probabilities, the generating-function identities (3.9)–(3.12) coefficient by coefficient, the Theorem 10 weighted example, both reversal examples, and the late sign change at `n=485`. Theorem 1 is verified exhaustively for all binary word pairs up to length 5 and ternary/quaternary length 3: tied win probabilities before `n0`, a lead of exactly one string at `n0`, strict ordering and both probabilities below `1/2` afterwards. Equal autocorrelation is equivalent to joint exchangeability at length 4; exactly two pairs per length have `R(1)=0` and a score trapped in `{-1,0,1}` forever. The repeat-hit probability satisfies `U(1)=V(1)` exactly while mean repeat gaps differ — timing, not frequency, is the mechanism. Cross-overlaps move the lead's size by up to ×1.31 but never its sign; the favorite's win probability is almost monotone for longer words; reversals under biased coins are real but rare (1/354 pairs at length 6). Unlike Penney's first-hit race, Litt's ranking is a total order by autocorrelation with an unbeatable minimum class. Standard library only; 31 tests, 15 benchmark tables.
