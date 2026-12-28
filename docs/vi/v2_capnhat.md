# Cập nhật v2: thêm 3 mùa đông, kết quả và phân tích phê phán (24/12/2026)

**Dự án:** Lập bản đồ vùng AOD cao ở Hà Nội khi có khoảng trống mây giả lập
**Nhóm:** Bùi Thanh Thảo, Fraser Harrison, Tôn Mạnh Kiên
**Người viết:** Bùi Thanh Thảo
**Ngày:** 24/12/2026
**Đọc kèm:**
- [Hướng dẫn tiếng Việt cho v1](Vietnamese.md)
- [Kết quả v2 (tiếng Anh)](../09_v2_multiwinter.md)
- [Code v2](../../03_multiwinter_extension/README.md)
- [Quy tắc ghi trước và sai lệch giao thức](../../03_multiwinter_extension/ADDENDA.md)

> **Cách đọc tài liệu này.** Mỗi kết quả có 3 phần:
> 1. **Kết quả:** số liệu và hình.
> 2. **Phân tích phê phán:** con số này có thể sai ở đâu, có cách giải thích nào khác, và hiệu ứng có lớn hơn
>    nhiễu không.
> 3. **Kết luận được phép nói:** câu mà báo cáo cuối được phép viết.
>
> Thuật ngữ chuyên môn giữ tiếng Anh (IoU, MAE, U-Net, fold, seed, threshold, cut-off).

---

## 1. Tóm tắt trong 1 phút

| Câu hỏi | Trả lời ngắn | Độ chắc chắn |
|---|---|---|
| v1 thiếu dữ liệu huấn luyện? | **Có vẻ thiếu mùa đông, không thiếu patch.** Thêm patch cùng mùa thì không giúp. Thêm mùa đông khác có vẻ giúp (so sánh chưa khớp điều kiện). | Vừa phải |
| Phương pháp tốt nhất (v2)? | **U-Net fill**, hơn IDW +0,030 IoU [0,022; 0,040]. Thắng IDW ở **cả 4 mùa đông** và với **cả 2 seed**. | Chắc chắn |
| Điền-rồi-lọc có hơn phân vùng trực tiếp (O1)? | **Có**, +0,019 [0,012; 0,027]. Lặp lại kết quả v1. | Chắc chắn |
| Thêm lượt bay trước/sau (time input) có giúp? | **Không giúp.** Báo cáo 20/12 viết "luôn kém hơn một chút"; câu này **phải sửa**. Với seed 7, chênh lệch nằm trong nhiễu. | Chắc: không giúp. Chưa chắc: có làm hại không |
| Vì sao IoU chênh nhau 0,14 giữa các mùa? | Chủ yếu do **tỷ lệ điểm thật sự "cao"** của từng mùa (r = 0,98), tức là do thước đo, không phải do mô hình | Chắc về xu hướng; chỉ có 4 điểm dữ liệu |
| Mây thật? | 65–80% ô bị **kín hoàn toàn**. Dưới mây dày 90–99%, IoU chỉ còn 0,23–0,28 | Chắc chắn |
| U-Net sai ở đâu? | Khi khoảng trống **xa điểm nhìn thấy (> 8 km)**, và khi nhiều điểm nằm **sát ngưỡng** | Mô tả (trung vị trên 1.127 ca, chưa kiểm định) |

---

## 2. Bối cảnh: v1 đã làm gì, v2 hỏi gì

v1 huấn luyện trên **1 mùa đông** (2023-24) và test **một lần** trên 2024-25. Trên test:
- U-Net chỉ hơn IDW **+0,006** IoU, nhỏ và sát nhiễu;
- chỉ có 17 ngày validation và 28 ngày test.

Giả thuyết của nhóm: **v1 thiếu dữ liệu**. Vì vậy chúng tôi tải thêm 3 mùa đông (2020-21, 2021-22, 2022-23).

![Dữ liệu theo mùa](../images/v2/fig_p2_data_per_winter.png)

*Hình 1.*
- **Dữ liệu:** 3 mùa mới cho khoảng 5× patch huấn luyện, và 95 ngày đánh giá (v1: 17).
- **Mùa 2024-25 (màu cam):** đã dùng làm test v1, nên trong v2 chỉ được "xem lại" (post-hoc). Mùa này không được
  dùng để huấn luyện hay chỉnh tham số.

**Cách đánh giá mới: leave-one-winter-out (LOWO).** Lần lượt giữ lại 1 trong 4 mùa phát triển, huấn luyện trên 3 mùa
còn lại, rồi chấm trên mùa giữ lại.
- **Ngưỡng "cao":** bằng p90 của 3 mùa huấn luyện, nên ngưỡng khác nhau theo fold (0,499–0,529).
- **Chọn checkpoint và chỉnh cut-off:** chỉ dùng dữ liệu của mùa huấn luyện.
- **Số bước huấn luyện:** ít nhất 5.000 bước như v1, làm tròn lên theo epoch nên thực tế là 5.448–6.130 bước; 27/28 lần chạy (kể cả seed 7) đạt loss tốt nhất ở epoch cuối.

Cách giả lập mây không đổi so với v1: lấy mặt nạ mây thật từ ngày khác rồi che lên ảnh trời quang.

![Giả lập khoảng trống](../../02_core_study/figures/fig_r2_gap_simulation.png)

*Hình 2.* Cách tạo một ca: ảnh trời quang (sự thật) + mặt nạ mây của ngày khác → phần bị che là phần phải đoán.

---

## 3. Bước 0: thêm patch từ **cùng** mùa đông có giúp không?

![Learning curve](../images/v2/fig_p3_learning_curve.png)

*Hình 3.* Huấn luyện lại U-Net fill của v1 với 25%, 50% và 100% số ảnh huấn luyện của 2023-24. Số bước giữ nguyên.

**Kết quả.** IoU validation gần như không đổi:

| Phần dữ liệu | IoU (seed 42) | IoU (seed 7) |
|---|---|---|
| 25% | 0,5704 | 0,5738 |
| 50% | 0,5721 | 0,5736 |
| 100% | 0,5737 | 0,5692 |

- Chênh lệch giữa hai seed (tới 0,0045) lớn hơn chênh lệch giữa các mức dữ liệu.
- U-Net vẫn hơn IDW (0,5489) khoảng 0,02 ở mọi mức.

**Phân tích phê phán.**
- **Không có nghĩa là "dữ liệu không quan trọng".** Kết quả chỉ nói: thêm ảnh từ cùng một mùa thì không mang
  thông tin mới. Các patch trong một mùa rất giống nhau: cùng kiểu khí tượng, cùng nguồn ô nhiễm.
- **Số bước bị giữ cố định.** Nhiều dữ liệu hơn với cùng số bước thì mỗi patch được xem ít lần hơn. Nếu cho
  nhiều bước hơn, kết quả có thể khác. Chúng tôi giữ số bước cố định để chỉ so dữ liệu với dữ liệu.

**Được phép nói:** "Với cùng số bước huấn luyện, thêm patch từ cùng mùa không cải thiện validation."

---

## 4. Kết quả chính: U-Net fill tốt nhất trong LOWO

![LOWO theo mùa](../images/v2/fig_p4_v2_lowo_iou.png)

*Hình 4.* IoU của từng phương pháp trên từng mùa giữ lại.
- U-Net fill (cam) hơn IDW ở cả 4 mùa (nhưng không phải lúc nào cũng cao nhất: 2023-24 U-Net fill (CAMS base) nhỉnh hơn).
- Nhưng **khoảng cách giữa các mùa lớn hơn khoảng cách giữa các phương pháp** (xem mục 5).

| Phương pháp | MAE | IoU (4 mùa gộp, 95 ngày) | Dải IoU giữa các mùa |
|---|---|---|---|
| **U-Net fill** | **0,0261** | **0,520** | 0,434–0,572 |
| U-Net fill (CAMS base) | 0,0268 | 0,514 | 0,416–0,571 |
| U-Net fill + time | 0,0270 | 0,504 | 0,407–0,550 |
| CAMS-anchored IDW | 0,0286 | 0,503 | 0,404–0,559 |
| U-Net segment | – | 0,501 | 0,405–0,549 |
| IDW | 0,0293 | 0,490 | 0,388–0,543 |
| CAMS + offset | 0,0531 | 0,250 | 0,161–0,330 |

![Chênh lệch theo cặp](../images/v2/fig_v3_paired_differences.png)

*Hình 5.* So sánh **theo cặp**: cùng ngày, cùng ô, cùng mặt nạ mây.
- Hình thoi là trung bình gộp, kèm khoảng tin cậy 95%; chấm nhỏ là từng mùa.
- **Màu xanh:** khoảng tin cậy không chứa 0, tức là có khác biệt thật. **Màu đỏ:** kém hơn rõ.

**Phân tích phê phán.**
- **Vì sao phải so theo cặp:** khoảng tin cậy của IoU tuyệt đối (ví dụ U-Net 0,463–0,576) chồng lên nhau rất
  nhiều, vì ngày dễ và ngày khó khác nhau quá xa. So theo cặp loại được biến động giữa các ngày, nên mới thấy
  được khác biệt 0,03.
- **Hiệu ứng nhỏ nhưng chắc:** +0,03 IoU là nhỏ. Nhưng nó dương ở **cả 4 mùa**, và lặp lại với seed thứ hai
  (+0,028, mục 7).
- **IoU chỉ tính trên 74/95 ngày.** 21 ngày còn lại không có điểm nào thật sự "cao" và cũng không có điểm nào
  được dự đoán "cao", nên IoU không xác định. MAE thì dùng đủ 95 ngày.
- **Cut-off được chỉnh trên inner-validation của mùa huấn luyện,** không phải trên mùa được chấm. Vì vậy không
  có rò rỉ thông tin từ mùa chấm.

**Được phép nói:** "U-Net fill cải thiện IoU so với IDW khoảng 0,03 (khoảng 6% tương đối). Cải thiện nhất quán qua
4 mùa và 2 seed. O1 (fill > segment) được lặp lại."

---

## 5. Phát hiện quan trọng: IoU phụ thuộc vào **tỷ lệ điểm cao** của mùa

![Tỷ lệ điểm cao và IoU](../images/v2/fig_v1_prevalence_vs_iou.png)

*Hình 6.* Mỗi điểm là một mùa đông. Trục ngang: % điểm ảnh **thật sự cao** trong vùng bị che. Trục dọc: IoU.

![Điều kiện từng mùa](../images/v2/fig_v2_winter_conditions.png)

*Hình 7.* AOD trung bình, tỷ lệ trời quang, và % điểm vượt ngưỡng của fold, theo từng mùa.

**Kết quả.**

| Mùa | % điểm cao trong vùng che | IoU IDW | IoU U-Net fill |
|---|---|---|---|
| 2021-22 | 3,1% | 0,388 | 0,434 |
| 2023-24 | 5,6% | 0,429 | 0,477 |
| 2022-23 | 10,4% | 0,524 | 0,540 |
| 2020-21 | 15,2% | 0,543 | 0,572 |
| 2024-25 (xem lại) | **40,6%** | 0,735 | 0,755 |

- Tương quan giữa % điểm cao và IoU của U-Net trên 4 mùa phát triển: **r = 0,98**.

**Phân tích phê phán.**
- **Đây là tính chất của thước đo IoU, không phải của mô hình.** Khi vùng "cao" lớn, đoán trúng dễ hơn. Khi vùng
  "cao" chỉ là vài đốm nhỏ, chỉ cần lệch biên một chút là IoU giảm mạnh.
- **Vì sao 2024-25 có IoU 0,75 mà các mùa khác chỉ khoảng 0,5:**
  - 2024-25 là mùa **ô nhiễm hơn hẳn**: AOD trung bình 0,44, so với 0,27–0,35 ở các mùa khác;
  - ngưỡng lấy từ các mùa sạch hơn, nên **36%** điểm vượt ngưỡng.
  - Vì vậy **không được** đọc 0,75 là "mô hình tốt hơn trên 2024-25".
- **Chỉ có 4 điểm.** r = 0,98 trên 4 điểm rất dễ xảy ra do ngẫu nhiên. Đây là bằng chứng gợi ý mạnh, không phải
  định luật.
- **Hệ quả cho báo cáo:**
  - không so IoU tuyệt đối giữa các mùa, hay giữa v1 và v2;
  - chỉ so **chênh lệch theo cặp** trên cùng một tập ca;
  - nên báo cáo thêm một thước đo ít phụ thuộc tỷ lệ, ví dụ MAE, hoặc "kỹ năng" so với một đường cơ sở.

**Được phép nói:** "Khác biệt IoU giữa các mùa chủ yếu phản ánh tỷ lệ điểm cao của mùa đó. Chỉ chênh lệch theo cặp
mới so sánh được giữa các phương pháp."

---

## 6. Xem lại mùa 2024-25 (post-hoc)

![v1 và v2 trên 2024-25](../images/v2/fig_p5_v1_vs_v2_margins.png)

*Hình 8.* Chênh lệch theo cặp trên mùa 2024-25: mô hình v1 (1 mùa) so với mô hình v2 (4 mùa).

**Kết quả.** Cách biệt U-Net fill − IDW tăng từ **+0,006 (v1)** lên **+0,020 [0,013; 0,028] (v2)**.

**Phân tích phê phán.**
- **Hai con số không khớp điều kiện:** ngưỡng, tập ca và số bước huấn luyện đều khác. Chấm ở ngưỡng 0,462 thì cách biệt của v2 chỉ khoảng +0,013; số này dùng cut-off chưa chỉnh (0,462) trên 26 ngày, còn +0,006 của v1 dùng cut-off đã chỉnh (0,452).
- **Mùa này đã được dùng hai lần.** Lần đầu là test v1 vào 19/12. Lần này dù thiết kế v2 không dựa trên kết quả
  2024-25, chúng tôi **đã biết** kết quả v1 trước khi thiết kế v2. Vì vậy đây không còn là test độc lập; gọi
  đúng tên là "xem lại".
- **Không so IoU tuyệt đối:** ngưỡng khác nhau (0,462 và 0,517) và mặt nạ khác nhau.
- **Kết quả nhất quán với LOWO** (+0,030), nên đáng tin hơn nếu chỉ đứng một mình.
- **Muốn có test sạch thì cần mùa 2025-26.**

**Được phép nói:** "Kết quả xem lại 2024-25 nhất quán với LOWO. Đây không phải test độc lập."

---

## 7. Time input (lượt bay trước/sau): **sửa lại kết luận**

### 7.1 Lặp lại với seed khác

![Seed 42 và seed 7](../images/v2/fig_v4_seed_repeat.png)

*Hình 9.* Cùng thiết kế, chỉ đổi seed từ 42 sang 7. Quy tắc diễn giải được ghi vào nhật ký **trước** khi huấn
luyện (Addendum A1).

| Chênh lệch IoU (4 mùa gộp) | Seed 42 | Seed 7 |
|---|---|---|
| U-Net fill − IDW | +0,030 [0,022; 0,040] | +0,028 [0,019; 0,037] |
| fill + time − fill | −0,016 [−0,025; −0,008] | **−0,004 [−0,010; +0,003]** |

**Kết quả.**
- **Chênh lệch giữa U-Net fill và IDW lặp lại gần như y hệt.**
- **Chênh lệch "time kém hơn" thì không lặp lại:** với seed 7, khoảng tin cậy chứa 0.
- Theo quy tắc đã ghi trước, báo cáo phải viết **"không có khác biệt rõ ràng; phụ thuộc seed"**.

### 7.2 Chẩn đoán: vì sao lượt bay bên cạnh không giúp?

![Chẩn đoán time input](../images/v2/fig_v6_time_diagnosis.png)

*Hình 10.*
- **A:** % điểm bị che mà lượt bay trước/sau nhìn thấy, khi huấn luyện và khi đánh giá.
- **B:** sai số khi lấy thẳng giá trị của lượt bay bên cạnh, so với IDW và U-Net, trên cùng các điểm đó.
- **C:** chênh lệch time − fill, theo mức độ phủ của lượt bên cạnh (seed 42).

**Kết quả.**
1. **Không có lệch phân phối.** Lượt bên cạnh phủ khoảng 45% điểm bị che khi huấn luyện, và 32–54% khi đánh giá.
2. **Lượt bên cạnh rất gần về thời gian, nhưng lại là ước lượng tệ.**
   - Trung vị độ lệch thời gian chỉ 1,6–2,7 giờ. Trong các lượt bên cạnh cách dưới 12 giờ, chỉ khoảng 40% là của vệ tinh còn lại. Tỷ lệ này chỉ được kiểm tra cho 2023-24 và 2024-25; các mùa 2020-23 chưa được kiểm tra.
   - Nhưng sai số tuyệt đối là **0,07–0,10**, so với **0,02–0,03** của IDW: kém khoảng **3 lần**.
3. **Mô hình time kém nhất ở chính những ca không có lượt bên cạnh** (−0,024). Ở đó các kênh thời gian toàn số 0.

**Phân tích phê phán.**
- **Điểm 2 gợi ý một giả thuyết (chưa kiểm định).** Giữa hai lượt bay, AOD Hà Nội có thể đã thay đổi
  (lớp biên khí quyển phát triển, giao thông giờ cao điểm), và khi hai lượt là hai vệ tinh khác nhau thì còn có thể
  có sai lệch hệ thống giữa chúng. Nếu vậy, "cùng chỗ, khác giờ" kém tin cậy hơn "cùng giờ, chỗ bên cạnh".
- **Điểm 3 chỉ đo trên seed 42.** Seed 42 là seed có chênh lệch lớn, nên phần C có thể phóng đại vấn đề. Đây
  là mô tả, không phải kiểm định.
- **Cách đưa thời gian vào còn thô.** Chỉ nối thêm 4 kênh. Các cách tốt hơn: gating, attention, hoặc chỉ dùng
  thời gian khi lượt hiện tại trống. Xem mục 12.

**Được phép nói:** "Trong thiết kế hiện tại, thêm lượt bay trước/sau **không cải thiện** kết quả. Lượt bay
bên cạnh trung bình sai lệch so với thực tế gấp khoảng 3 lần IDW."
**Không được nói:** "time input làm hại".

---

## 8. Mây thật (O2) với mô hình v2

![Mây thật v2](../images/v2/fig_v5_real_cloud_v2.png)

*Hình 11.*
- **A:** tỷ lệ các mức che phủ mây thật trên các ô 64 × 64 km, theo mùa.
- **B–C:** IoU của các phương pháp khi dùng **mặt nạ mây thật** của Hà Nội (cùng mùa, ngày khác) theo 3 mức, và
  khi **kín 100%**.

**Kết quả.**
- **A: 65–80% số ô kín hoàn toàn (≥ 99%).** Mức 20–65% mà benchmark mô phỏng chỉ chiếm 2,5–7,8%.

- **B: IoU theo mức mây** (IoU, kèm khoảng tin cậy 95%):

  | Mức mây | IDW | U-Net fill | CAMS-anchored IDW | U-Net fill (CAMS base) |
  |---|---|---|---|---|
  | 20–65% | 0,458 | **0,486** | 0,473 | 0,482 |
  | 65–90% | 0,320 | 0,337 | **0,350** | 0,343 |
  | 90–99% | 0,228 | 0,254 | **0,277** | 0,265 |

  - U-Net fill vẫn hơn IDW rõ ở cả 3 mức: +0,028, +0,017 và +0,026, khoảng tin cậy đều > 0.
  - Khi mây dày lên, **phương pháp dùng CAMS dẫn đầu**.

- **C: kín 100%:**
  - CAMS thô đạt IoU 0,184. Đoán "tất cả đều cao" đạt 0,116.
  - CAMS thô hơn đoán "tất cả đều cao" một chút: +0,042 [0,018; 0,067].

**Phân tích phê phán.**
- **Kết quả nổi bật là IoU thấp,** không phải phương pháp nào thắng. Dưới mây 90–99%, phương pháp tốt nhất cũng
  chỉ đạt 0,28. Trong khi đó, đó lại là trường hợp phổ biến nhất trên thực tế.
- **Vì sao CAMS dẫn đầu khi mây dày:**
  - khi gần như không còn điểm nhìn thấy, nội suy không gian không có gì để dựa vào;
  - CAMS là mô hình dự báo, nên vẫn có giá trị ở mọi điểm;
  - điều này ủng hộ hướng **kết hợp nguồn khác** (CAMS, vệ tinh địa tĩnh).
- **Kết quả kín 100% khác với v1.** Trên test v1, phương pháp có IoU cao nhất (CAMS thô) không hơn rõ "tất cả đều cao" (kể cả khi tính ngày hợp rỗng là 1); phép so theo cặp này chỉ được tính cho CAMS thô. Ở v2 thì CAMS thô
  hơn, nhưng chỉ 0,04 và IoU vẫn rất thấp. Khác biệt có thể đến từ mùa, ngưỡng hoặc cut-off khác nhau. Không nên
  diễn giải quá mức.
- **Hai giới hạn:**
  - đây vẫn là mây giả lập, chỉ có hình dạng thật: sự thật vẫn là ảnh trời quang;
  - dưới mây thật, AOD có thể khác hẳn: mây thường đi kèm độ ẩm cao và AOD cao.

**Được phép nói:** "Phương pháp hiện tại chỉ hữu ích khi mây che dưới khoảng 65%. Trường hợp này hiếm, chỉ chiếm
khoảng 5% số ô. Với mây dày, cần nguồn dữ liệu khác."

---

## 9. Thư viện ca: dự đoán đúng và dự đoán sai

### 9.0 Cách chọn ca (để không "chọn ca đẹp")

Script `03_multiwinter_extension/15_case_gallery.py` chọn ca theo **quy tắc cố định**. Quy tắc được ghi vào nhật ký trước khi xem bất kỳ
hình nào (Addendum A3).
- **Chỉ xét ca có cả hai loại điểm,** tức là có biên thật để tìm: ít nhất 150 điểm thật sự cao và 150 điểm không
  cao trong vùng che. Có **1.127** ca như vậy, trong tổng số 5.637.
- **Mỗi nhóm lấy 2 ca đứng đầu** theo một tiêu chí xếp hạng.
- **Mô hình và cut-off:** mô hình seed 42 của từng fold, cut-off đã chỉnh của fold đó.

**Cách đọc mỗi hàng 6 ô:**
1. sự thật;
2. đầu vào (phần nhìn thấy);
3. IDW;
4. U-Net fill;
5. bản đồ "cao" của IDW;
6. bản đồ "cao" của U-Net.

Màu trên bản đồ "cao":

| Màu | Ý nghĩa |
|---|---|
| Xanh lá | đúng: cao |
| Trắng | đúng: không cao |
| **Cam** | **báo động giả** |
| **Tím** | **bỏ sót** |
| Xám nhạt | ngoài vùng che |
| Xám đậm | không có số liệu |

Nhãn bên trái mỗi hàng ghi:
- mùa và ngày;
- "mây": % ô bị che;
- "cao": % điểm bị che thật sự cao;
- "k/c TB": khoảng cách trung bình tới điểm nhìn thấy, tính bằng km.

### 9.1 Dự đoán đúng

![Đúng](../images/v2/fig_v7_gallery_correct.png)

| Ca | Mây | Cao | K/c TB | % điểm sát ngưỡng (±0,05) | IoU IDW → U-Net | MAE IDW → U-Net |
|---|---|---|---|---|---|---|
| 2023-24 · 28/12/2023 | 57% | 68% | 4 km | **2%** | 0,995 → 0,993 | 0,037 → 0,026 |
| 2020-21 · 02/01/2021 | 21% | 34% | 5 km | **4%** | 0,988 → 0,988 | 0,040 → 0,035 |

**Vì sao đúng:**
- **Khoảng trống gần điểm nhìn thấy:** trung bình 4–5 km.
- **Gần như không có điểm sát ngưỡng:** 2–4%, trong khi trung vị của tất cả các ca là 27%. Vùng "cao" và vùng
  "không cao" cách ngưỡng rất xa, nên sai số nhỏ không làm đổi kết quả.

**Phân tích phê phán:**
- **Đây là ca dễ cho mọi phương pháp:** IDW cũng đạt 0,99. Vì vậy các ca này không chứng minh U-Net giỏi; chúng
  chỉ cho thấy khi bài toán dễ thì phương pháp nào cũng làm được.
- **Điểm U-Net hơn ở đây là MAE thấp hơn.** Trong ca 28/12, U-Net giữ được dải AOD cao ở giữa ảnh, còn IDW làm
  mờ nó. Nhưng vì vùng đó vượt ngưỡng rất xa, nên IoU không đổi.

### 9.2 Báo động giả: dự đoán "cao" nhưng thật ra không cao

![Báo động giả](../images/v2/fig_v7_gallery_false_alarm.png)

| Ca | Mây | Cao | K/c TB | Báo động giả (% vùng che) | IoU IDW / U-Net | MAE IDW → U-Net |
|---|---|---|---|---|---|---|
| 2021-22 · 25/02/2022 | 59% | 27% | 16 km | **72%** | 0,26 / 0,27 | 0,151 → 0,141 |
| 2022-23 · 16/12/2022 | 65% | 44% | 18 km | **56%** | 0,44 / 0,44 | 0,335 → 0,289 |

**Vì sao sai.** Hai ca có cùng một kiểu, nhìn rõ ở ô "Sự thật":
- **Phần nhìn thấy là rìa một đám khói/bụi AOD cao,** ở góc dưới bên trái.
- **Phần bị che (phía trên bên phải) thật ra là không khí sạch hơn nhiều:** màu tím, AOD khoảng 0,3.
- **Cả IDW và U-Net đều "kéo dài" giá trị cao** từ phần nhìn thấy vào vùng che. Vì vậy cả vùng che bị tô cam.
- Ca 16/12/2022 có MAE 0,29–0,34, gấp khoảng 10 lần trung bình.

**Phân tích phê phán:**
- **Đây là giới hạn về thông tin, không chỉ là lỗi mô hình.** Từ phần nhìn thấy, không có dấu hiệu nào cho biết
  đám khói kết thúc ở đâu. Một con người nhìn đầu vào cũng sẽ đoán sai.
- **U-Net giảm MAE một chút** (0,335 → 0,289): nó "dè dặt" hơn IDW và kéo giá trị về gần trung bình. Nhưng mức
  giảm chưa đủ để xuống dưới ngưỡng, nên bản đồ "cao" vẫn sai y hệt.
- **Khoảng cách 16–18 km, lớn hơn rất nhiều so với trung vị 2,3 km.** Xem mục 9.7: đây chính là vùng mà mọi
  phương pháp đều yếu.
- **Hướng cải thiện:** CAMS có thể cho biết đám khói kéo dài tới đâu, vì CAMS thấy cả vùng. Nhưng CAMS có độ phân
  giải thô (khoảng 40 km), nên có thể vẫn không đủ.

### 9.3 Bỏ sót: thật ra cao nhưng dự đoán không cao

![Bỏ sót](../images/v2/fig_v7_gallery_missed.png)

| Ca | Mây | Cao | K/c TB | Bỏ sót (% vùng che) | IoU IDW / U-Net | MAE IDW → U-Net |
|---|---|---|---|---|---|---|
| 2022-23 · 20/12/2022 | 23% | 60% | 10 km | **60%** | 0,00 / 0,00 | 0,235 → 0,253 |
| 2020-21 · 14/01/2021 | 59% | 66% | 14 km | **60%** | 0,16 / 0,09 | 0,119 → 0,118 |

**Vì sao sai.** Đây là **hình ảnh ngược lại** của báo động giả:
- **Ca 20/12/2022:** phần nhìn thấy toàn AOD thấp (tím đậm), còn đám AOD cao (cam, góc trên bên phải) **nằm hoàn
  toàn trong vùng bị che**. Không phương pháp nào có thông tin để biết có đám này, nên IoU = 0 với cả hai.
- **Ca 14/01/2021:** vùng cao lớn ở phía dưới bị che. Phần nhìn thấy ở trên có AOD trung bình. Cả hai phương pháp
  đoán ở mức trung bình, dưới ngưỡng.

**Phân tích phê phán:**
- **Ca 20/12/2022 là ví dụ rõ nhất về giới hạn của nội suy không gian:** muốn thấy một đám khói bị che hoàn toàn,
  bắt buộc phải có nguồn khác.
- **U-Net bỏ sót nhiều hơn IDW một chút ở ca 14/01/2021** (IoU 0,16 → 0,09). Ở ca này, khi không chắc, U-Net kéo
  giá trị về gần mức trung bình. Hiện tượng này cũng giải thích mục 9.5.
- **Cùng ngày có thể có kết quả ngược nhau.** Ngày 14/01/2021 cũng xuất hiện ở nhóm "U-Net tốt hơn" (mục 9.4),
  với một ô khác. Tức là trong cùng một ngày, ô này U-Net làm tốt, ô kia làm kém, tuỳ vào hình dạng vùng che so với
  đám khói.

### 9.4 U-Net tốt hơn IDW nhiều nhất

![U-Net tốt hơn](../images/v2/fig_v7_gallery_unet_helps.png)

| Ca | Mây | Cao | K/c TB | IoU IDW → U-Net | MAE IDW → U-Net |
|---|---|---|---|---|---|
| 2020-21 · 14/01/2021 (ô khác) | 54% | 91% | 16 km | 0,35 → **0,69** | 0,193 → 0,164 |
| 2020-21 · 18/01/2021 | 44% | 18% | 6 km | 0,53 → **0,82** | 0,044 → 0,029 |

**Vì sao U-Net tốt hơn:**
- **Ca 18/01/2021 là ví dụ đẹp nhất.** Đám AOD cao có dạng **dải kéo dài** theo hướng tây bắc – đông nam (theo
  hướng gió). U-Net giữ được hình dạng dải đó và cắt biên gọn. IDW thì "nở" đám cao ra mọi hướng, gây báo động giả
  (cam) ở phía tây.
  - Đây đúng là điều mạng tích chập học được từ hàng chục nghìn patch: AOD thường có cấu trúc **dải và gradient**,
    không tròn đều như IDW giả định.
- **Ca 14/01/2021:** IDW tạo ra các "tia" (artifact của nội suy theo 8 điểm gần nhất), nên cắt vùng cao thành
  nhiều sọc. U-Net cho bề mặt mượt hơn và theo đúng gradient tăng về phía tây nam.

**Phân tích phê phán:**
- **Hai ca này có điểm chung:** vùng che **liền khối** và có **gradient rõ** ở phần nhìn thấy.
- **Nhưng chúng là cực trị.** Trên toàn bộ 1.127 ca, U-Net hơn IDW ở **72%** số ca, bằng nhau ở 5%, và kém hơn ở
  23%. Mức cải thiện điển hình nhỏ hơn nhiều so với +0,3 ở đây.

### 9.5 U-Net kém hơn IDW nhiều nhất

![U-Net kém hơn](../images/v2/fig_v7_gallery_unet_hurts.png)

| Ca | Mây | Cao | K/c TB | IoU IDW → U-Net | MAE IDW → U-Net |
|---|---|---|---|---|---|
| 2022-23 · 20/12/2022 (ô khác) | 60% | 25% | 6 km | 0,38 → **0,03** | 0,075 → 0,096 |
| 2022-23 · 25/12/2022 | 27% | 48% | 9 km | 0,68 → **0,42** | 0,053 → 0,076 |

**Vì sao U-Net kém hơn:**
- **Cả hai ca, U-Net "dè dặt" quá mức.** Vùng che chứa một đám AOD cao, cam ở góc trên. U-Net kéo giá trị về gần
  trung bình, nên **bỏ sót** (tím).
- **IDW may mắn hơn:** nó kéo thẳng giá trị cao từ vài điểm nhìn thấy ở rìa vào, nên trúng một phần.
- Ở ca thứ hai, MAE của U-Net cũng tệ hơn (0,053 → 0,076). Tức là không chỉ sai biên mà sai cả giá trị.

**Phân tích phê phán:**
- **Đây là mặt trái của hành vi ở mục 9.4.** U-Net học được rằng "trung bình thì kéo về giữa là an toàn". Điều
  này đúng cho MAE, vì đó là thứ hàm loss L1 tối ưu. Nhưng nó làm hại các đỉnh AOD, tức là chính thứ bài toán cần
  tìm.
- **Gợi ý cải tiến (mục 12):** thêm vào hàm loss một thành phần nhắm vào bản đồ "cao", ví dụ Dice hoặc boundary
  loss. Khi đó mô hình bị phạt nếu bỏ sót đỉnh.
- **Cả hai ca đều thuộc mùa 2022-23 và cách nhau 5 ngày.** Có thể đợt ô nhiễm cuối tháng 12/2022 có hình thái
  khác các mùa khác. Chưa kiểm chứng.

### 9.6 Khoảng trống xa điểm nhìn thấy nhất

![Khoảng trống xa](../images/v2/fig_v7_gallery_far_gap.png)

| Ca | Mây | Cao | K/c TB | IoU IDW / U-Net | MAE IDW → U-Net |
|---|---|---|---|---|---|
| 2022-23 · 26/02/2023 (ô 1) | 61% | 22% | **20 km** | 0,34 / 0,11 | 0,088 → 0,068 |
| 2022-23 · 26/02/2023 (ô 2) | 63% | 11% | **19 km** | 0,00 / 0,00 | 0,090 → 0,092 |

**Vì sao khó:**
- **Ô 1 là một nghịch lý:** U-Net có MAE **tốt hơn** IDW (0,068 so với 0,088) nhưng IoU **kém hơn** (0,11 so với
  0,34).
  - IDW kéo dài một "lưỡi" AOD cao từ rìa vào giữa vùng che. Nó trúng một phần vùng cao thật, nhưng gây nhiều
    báo động giả.
  - U-Net đoán một bề mặt mượt hơn và gần đúng hơn về giá trị, nhưng nằm dưới ngưỡng.
  - **Sai số thấp không đảm bảo bản đồ "cao" đúng.**
- **Ô 2:** vùng cao nhỏ, ở góc xa nhất. Không phương pháp nào thấy được.

**Phân tích phê phán:**
- **Hai ô là hai ô kề nhau của cùng một ảnh.** Bước chọn ca chỉ loại các ô trùng hệt nhau, không loại ô kề nhau.
  Vì vậy nhóm này thực chất chỉ có 1 tình huống. Lần sau nên chọn tối đa 1 ô mỗi ngày.

### 9.7 Không chỉ là ví dụ: quy luật trên toàn bộ 1.127 ca

**Theo khoảng cách** tới điểm nhìn thấy (trung vị IoU):

| K/c TB | Số ca | IDW | U-Net fill | Ai hơn? |
|---|---|---|---|---|
| ≤ 4 km | 809 | 0,712 | **0,738** | U-Net |
| 4–8 km | 160 | 0,565 | **0,584** | U-Net |
| 8–16 km | 127 | **0,333** | 0,322 | ngang nhau |
| > 16 km | 31 | **0,170** | 0,102 | IDW (ít ca) |

**Theo tỷ lệ điểm sát ngưỡng** (±0,05):

| Nhóm (theo tứ phân vị) | % sát ngưỡng | IDW | U-Net fill |
|---|---|---|---|
| Q1: ít sát ngưỡng | 14% | 0,763 | 0,810 |
| Q2 | 23% | 0,691 | 0,717 |
| Q3 | 32% | 0,651 | 0,657 |
| Q4: nhiều sát ngưỡng | 45% | 0,586 | 0,606 |

Tương quan hạng Spearman với IoU của U-Net:
- khoảng cách: **−0,45**;
- tỷ lệ sát ngưỡng: −0,30;
- % mây: −0,18.

**Kết luận từ thư viện ca:**
1. **Theo trung vị từng nhóm (mô tả, chưa kiểm định), U-Net chỉ hơn IDW khi khoảng trống gần điểm nhìn thấy (≤ 8 km).** Xa hơn, lợi thế không còn. Trên 16 km,
   U-Net có thể kém hơn, nhưng chỉ có 31 ca nên chưa chắc.
2. **Lợi thế của U-Net giảm dần khi nhiều điểm nằm sát ngưỡng:** +0,047 ở Q1, chỉ +0,02 ở Q4. Ở vùng sát ngưỡng,
   một sai số nhỏ cũng làm đổi kết quả "cao/không cao".
3. **Hai kiểu lỗi chính đều là thiếu thông tin, không chỉ là mô hình yếu:**
   - **báo động giả** khi phần nhìn thấy là rìa đám khói;
   - **bỏ sót** khi đám khói bị che hoàn toàn.
4. **U-Net có xu hướng kéo giá trị về trung bình.** Điều này giúp MAE, nhưng làm hại các đỉnh AOD.

---

## 10. Đóng góp của Fraser: NCA (Pull Request #1)

Fraser thử một mô hình rất nhỏ là **Neural Cellular Automata** (NCA): chỉ **120 tham số**, so với hàng triệu
tham số của U-Net.
- **Cách hoạt động:** lặp một quy tắc cục bộ 8 lần để sửa bản đồ IDW.
- **Phạm vi:** chỉ trên 999 ca validation của 2023-24, không đụng tới test.

Thảo đã kiểm tra lại điều kiện so sánh, rồi thêm hai commit vào PR:
- tái tạo bảng kết quả trong môi trường của bản phát hành, nơi IDW khớp v1 tới từng ngày;
- thêm bảng so sánh với U-Net v1 **trong cùng điều kiện**.

| So sánh (cùng 999 ca) | Điều kiện | MAE | IoU |
|---|---|---|---|
| NCA 1 mùa − U-Net fill | **khớp hoàn toàn** (cùng dữ liệu, khoảng 5.000 bước, cùng điểm xuất phát IDW) | không khác | không khác |
| NCA 1 mùa (xuất phát CAMS) − U-Net fill (CAMS base) | **không khớp**: U-Net này huấn luyện trên mặt nạ mây dày | NCA tốt hơn −0,0012 | không khác |
| NCA 4 mùa (CAMS) − U-Net fill | **không khớp**: 4 mùa, gấp khoảng 5 lần số bước | NCA tốt hơn | không khác |

**Phân tích phê phán:**
- **Một mô hình 120 tham số ngang U-Net trong điều kiện khớp hoàn toàn.** Điều này gợi ý rằng phần lớn những gì
  U-Net học được là **làm mượt có điều kiện quanh IDW**, không phải cấu trúc phức tạp.
- **NCA thắng về MAE nhưng không thắng về IoU.** Đây lại là hiện tượng "sai số thấp ≠ bản đồ đúng" của mục 9.6.
- **Cả hai bên đều có lợi thế khi chọn mô hình:**
  - U-Net v1 chọn checkpoint theo loss trên chính các ca validation này;
  - kiến trúc NCA được chọn sau khi nhìn validation.
- **Chưa biết NCA làm thế nào dưới LOWO v2.** Nếu kết quả giữ được ở đó, NCA là ứng viên tốt cho thiết kế "nhỏ,
  dễ giải thích".

Code và kết quả: [experiments/nca/](../../experiments/nca/README.md).

---

## 11. Những gì v2 **chưa** chứng minh được

1. **Không có test độc lập mới.** 2024-25 đã dùng hai lần. Cần mùa 2025-26.
2. **Mỗi kiến trúc chỉ có 1 seed,** trừ U-Net fill và time (2 seed). Các chênh lệch nhỏ hơn khoảng 0,01 IoU giữa
   hai kiến trúc **không đáng tin**.
3. **Đây là mây giả lập.** Sự thật luôn là ảnh trời quang. Dưới mây thật, AOD có thể khác hệ thống.
4. **IoU phụ thuộc tỷ lệ điểm cao,** nên không so được giữa các mùa.
5. **Ngưỡng p90 là một lựa chọn.** Ngưỡng theo tiêu chuẩn sức khỏe (từ PM2.5) có thể cho kết quả khác.
6. **Không kiểm chứng với mặt đất cho các mùa mới.** Dữ liệu PM2.5 OpenAQ trước 2023 rất ít.

---

## 12. Việc tiếp theo

**Trước 30/12:**
1. **Viết phần v2 trong báo cáo cuối,** đặt cạnh v1. v1 vẫn là nghiên cứu đã đăng ký trước. Kiểm tra lại mọi con
   số so với file kết quả.
2. **Gộp PR #1 (NCA) và phát hành `v1.1.0`.**
   - Gồm code, kết quả và tài liệu. Không có dữ liệu thô, không có dữ liệu trạm PM2.5.
   - Quét toàn bộ để chắc chắn không có key, token, client ID, email hay đường dẫn máy cá nhân.

**Cải tiến mô hình** (mỗi thay đổi kiểm tra trên cùng 4 fold, quy tắc ghi trước):
- **Loss nhắm vào bản đồ "cao":** L1 + Dice hoặc boundary, để giảm xu hướng kéo về trung bình (mục 9.5).
- **Trường nhìn rộng hơn cho khoảng trống xa (> 8 km):** dilated convolution, hoặc dùng CAMS làm kênh toàn cục.
- **Dùng thời gian thông minh hơn:** gating hoặc attention, chỉ dùng khi lượt hiện tại trống, và hiệu chỉnh sai
  lệch Terra/Aqua.
- **Nhiều seed (ensemble):** vừa ổn định kết quả, vừa cho độ bất định từng điểm ảnh.
- **NCA dưới LOWO.**

**Đọc thêm** (Fraser và Kiên): mỗi người 3–4 bài.
- **Inpainting:** partial convolution.
- **Kết hợp nguồn khác:** MAIAC với Himawari-8/9 (vệ tinh địa tĩnh, chụp Hà Nội mỗi 10 phút).
- **Khác biệt Terra/Aqua** trong AOD.
- **Huấn luyện nhiều năm, test năm mới** (domain shift).

---

## 13. Lấy dữ liệu

Dữ liệu MAIAC thô không nằm trong repository. Danh sách 446 file theo ngày, kèm checksum SHA-256, nằm trong
`data/raw/maiac/winter_<yyyy_yyyy>/manifest.csv`. Cách tải và dựng lại mô tả trong
[03_multiwinter_extension/README.md](../../03_multiwinter_extension/README.md).

Dữ liệu trạm PM2.5 (OpenAQ) **không** được phân phối lại, vì giấy phép chưa rõ.

---

## Phụ lục: file nguồn của mọi con số

| Nội dung | File |
|---|---|
| LOWO | `03_multiwinter_extension/results/v2_results.csv`, `v2_paired.csv` |
| Seed 7 | `03_multiwinter_extension/seed7/results/v2_paired.csv` |
| Xem lại 2024-25 | `03_multiwinter_extension/results/v2_secondlook_*.csv` |
| Điều kiện từng mùa | `03_multiwinter_extension/results/winter_conditions.csv` |
| Mây thật v2 | `03_multiwinter_extension/results/realcloud_v2_*.csv` |
| Chẩn đoán time | `03_multiwinter_extension/results/time_diag_*.csv` |
| Thư viện ca | `03_multiwinter_extension/results/case_gallery.csv` (ca được chọn), `case_stats.csv` (mọi ca) |
| Quy tắc ghi trước | `03_multiwinter_extension/ADDENDA.md` (Addendum A1, A2, A3) |
| Hình | `03_multiwinter_extension/14_v2_figures.py`, `15_case_gallery.py` → `docs/images/v2/` |
