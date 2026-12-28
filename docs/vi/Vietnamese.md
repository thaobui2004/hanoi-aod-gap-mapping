# Hiểu toàn bộ dự án từ A đến Z (bản tiếng Việt)

> **Ghi chú: Tài liệu này được viết riêng cho Kiên.** Mục tiêu là để Kiên, dù mới biết một chút về Computer Vision (thị giác máy tính), vẫn hiểu được **toàn bộ** dự án: bài toán là gì, dữ liệu ở đâu ra, mô hình làm gì, vì sao chọn cách đánh giá này, và kết quả nói lên điều gì. Tài liệu đi từ **tổng quan → chi tiết**, có **rất nhiều hình**. Thuật ngữ tiếng Anh được giữ nguyên, kèm nghĩa tiếng Việt trong ngoặc; mỗi thuật ngữ có link **"🔎 xem ảnh trên Google"** để Kiên xem thêm hình minh họa.
>
> Đọc tuần tự là tốt nhất. Nếu muốn tự chạy và xem từng bước, mở notebook [`notebooks/demo_end_to_end.ipynb`](../../notebooks/demo_end_to_end.ipynb) (chạy trên laptop, không cần GPU, không cần API key).

## Mục lục

1. [Tóm tắt 1 phút](#1-tóm-tắt-1-phút)
2. [Bài toán: vì sao lại cần dự án này?](#2-bài-toán-vì-sao-lại-cần-dự-án-này)
3. [Kiến thức nền: ảnh, pixel, ngưỡng, IoU](#3-kiến-thức-nền-ảnh-pixel-ngưỡng-iou)
4. [Dữ liệu](#4-dữ-liệu)
5. [Tạo "bài kiểm tra": che mây giả lên ảnh trời quang](#5-tạo-bài-kiểm-tra-che-mây-giả-lên-ảnh-trời-quang)
6. [Các phương pháp đơn giản (baseline)](#6-các-phương-pháp-đơn-giản-baseline)
7. [Hai thiết kế U-Net: "lấp rồi lọc ngưỡng" và "phân vùng trực tiếp"](#7-hai-thiết-kế-u-net)
8. [Chấm điểm và thống kê: làm sao biết ai thắng thật?](#8-chấm-điểm-và-thống-kê)
9. [Quy trình trung thực: chốt trước, mở test một lần](#9-quy-trình-trung-thực)
10. [Kết quả Q1: lấp hay phân vùng?](#10-kết-quả-q1-lấp-hay-phân-vùng)
11. [Kết quả Q2: khi gặp mây thật](#11-kết-quả-q2-khi-gặp-mây-thật)
12. [Kết quả Q3: kiểm tra bằng trạm đo PM2.5](#12-kết-quả-q3-kiểm-tra-bằng-trạm-đo-pm25)
13. [Ý nghĩa, hạn chế và bài học](#13-ý-nghĩa-hạn-chế-và-bài-học)
14. [Code nằm ở đâu, chạy thế nào](#14-code-nằm-ở-đâu-chạy-thế-nào)
15. [Phụ lục: bảng thuật ngữ (có link ảnh Google)](#15-phụ-lục-bảng-thuật-ngữ)

---

## 1. Tóm tắt 1 phút

![Tổng quan](../images/overview.png)

* **Vấn đề:** Vệ tinh đo được độ mờ của không khí (**AOD**) ở Hà Nội, nhưng mùa đông mây che gần hết, nên bản đồ bị thủng lỗ chỗ.
* **Câu hỏi chính (Q1):** Muốn biết **chỗ nào trong lỗ mây có không khí rất mờ** ("AOD cao"), thì nên để mạng nơ-ron **đoán giá trị rồi áp ngưỡng** (*fill then threshold*), hay **đoán thẳng cao / không cao** (*direct segmentation*)?
* **Trả lời:** "Đoán giá trị rồi áp ngưỡng" thắng, nhưng chỉ hơn một chút (IoU 0,734 so với 0,728). Mô hình tốt nhất là **U-Net dùng thêm dự báo CAMS làm nền** (IoU 0,739).
* **Phát hiện quan trọng (Q2):** Mây thật hầu như **hoặc không có, hoặc che kín**. 68–81% số ô 64×64 km bị che kín, trong khi kiểu "che một phần 20–65%" mà mọi người hay thử nghiệm chỉ chiếm 2,5–8%. Khi mây che kín, trên mùa test **phương pháp tốt nhất (CAMS thô) không giỏi hơn rõ việc đoán bừa "chỗ nào cũng cao"** (trên validation thì dự báo CAMS giỏi hơn).
* **Kiểm tra bằng trạm đo (Q3):** Giá trị lấp vẫn "ăn khớp" với bụi PM2.5 đo dưới đất (r ≈ 0,6), nhưng trạm đo không đủ tinh để phân biệt phương pháp nào hơn.

---

## 2. Bài toán: vì sao lại cần dự án này?

### 2.1 AOD là gì?

**AOD** (*Aerosol Optical Depth*, độ dày quang học sol khí) là một con số cho biết **các hạt bụi, khói trong không khí chặn bao nhiêu ánh sáng mặt trời**. Không có đơn vị. AOD càng cao, không khí càng mờ, thường là càng ô nhiễm. [🔎 xem ảnh trên Google](https://www.google.com/search?tbm=isch&q=aerosol+optical+depth+map)

Vệ tinh **Terra** và **Aqua** của NASA mang cảm biến **MODIS**, mỗi ngày bay qua Hà Nội khoảng 1–2 lần. Thuật toán **MAIAC** biến ảnh MODIS thành bản đồ AOD với mỗi ô (pixel) rộng 1 km × 1 km.

### 2.2 Vấn đề: mây

Vệ tinh **không nhìn xuyên qua mây**. Mùa đông Hà Nội (tháng 12–2) vừa ô nhiễm nhất vừa nhiều mây nhất. Hình dưới là một lượt bay thật:

![Một lượt bay](images/n01_mot_luot_bay.png)

*Trái: AOD đo được. Giữa: xám = mây, xanh = có số liệu. Phải: dự báo CAMS cho cùng thời điểm (sẽ giải thích ở phần 4).* Đây là một trong những lượt bay **quang nhất**; đa số lượt bay gần như chẳng thấy gì:

![Tần suất nhìn thấy](images/n02_tan_suat_nhin_thay.png)

*Mỗi cột là số lượt bay; trục ngang là % diện tích nhìn thấy được. Đa số lượt bay chỉ thấy vài phần trăm.*

### 2.3 Người dùng cần gì?

Các nghiên cứu trước thường **lấp lỗ** (*gap filling*) rồi chấm xem giá trị lấp **sai bao nhiêu** (ví dụ MAE, sai số tuyệt đối trung bình). Nhưng với cảnh báo sức khỏe, câu hỏi thực tế là: **"Chỗ nào đang vượt mức nguy hiểm?"**. Một bản đồ có sai số trung bình nhỏ vẫn có thể vẽ **sai ranh giới** vùng ô nhiễm, vì chỉ cần sai một chút ở gần ngưỡng là pixel bị "lật" sang phía sai.

👉 Vì vậy nhóm biến bài toán thành **bài toán Computer Vision: phân vùng (segmentation) vùng "AOD cao" bên trong lỗ mây**.

```mermaid
flowchart LR
    A[Ảnh AOD 64×64<br/>có lỗ mây] --> B[Mô hình]
    C[Dự báo CAMS] --> B
    B --> D[Bản đồ 2 màu:<br/>pixel nào trong lỗ là 'cao']
    D --> E[So với sự thật → IoU]
```

---

## 3. Kiến thức nền: ảnh, pixel, ngưỡng, IoU

### 3.1 Ảnh và pixel

Với máy tính, một bản đồ AOD chỉ là **một bảng số** (ma trận). Mỗi ô của bảng là một **pixel**, mang một giá trị AOD. Ảnh của dự án có kích thước 64 × 64 pixel, tức 64 km × 64 km. [🔎 xem ảnh](https://www.google.com/search?tbm=isch&q=image+as+matrix+of+pixels)

![Pixel là gì](images/v01_pixel_la_gi.png)

### 3.2 Ngưỡng (threshold): "cao" là bao nhiêu?

Nhóm định nghĩa pixel **"cao"** khi **AOD ≥ 0,462**. Con số này là **phân vị 90** (*90th percentile*) của các giá trị hợp lệ trong vùng Hà Nội mùa 2023-24 (vùng dùng để validation; riêng các patch huấn luyện ngoài vùng cho 0,357): chỉ 10% giá trị lớn hơn nó. Ngưỡng được **chốt trước khi huấn luyện bất kỳ mô hình nào**, để không ai "chỉnh ngưỡng cho đẹp kết quả". Áp ngưỡng biến ảnh số thành ảnh 2 màu (gọi là *binary mask*, mặt nạ nhị phân): [🔎 xem ảnh](https://www.google.com/search?tbm=isch&q=image+thresholding+binary+mask)

![Ngưỡng](images/v02_nguong.png)

Phân bố AOD của hai mùa đông rất khác nhau:

![Phân bố AOD](images/n03_phan_bo_aod.png)

⚠️ **Rất quan trọng:** Mùa 2024-25 (dùng để test) **mờ hơn nhiều**. Với cùng ngưỡng, **48,9%** pixel bị che ở tập test là "cao", trong khi ở validation chỉ **11,4%**. Hệ quả là **không được so điểm IoU giữa hai mùa**; chỉ so các phương pháp **trong cùng một mùa**.

### 3.3 Segmentation (phân vùng ảnh)

*Semantic segmentation* (phân vùng ngữ nghĩa) là gán **nhãn cho từng pixel**, ví dụ "đường / người / xe" trong ảnh xe tự lái. Ở đây chỉ có 2 nhãn: **cao / không cao**. [🔎 xem ảnh](https://www.google.com/search?tbm=isch&q=semantic+segmentation+example)

### 3.4 IoU: chấm điểm một bản đồ phân vùng

**IoU** (*Intersection over Union*, tỉ lệ giao trên hợp) đo mức **trùng khớp** giữa vùng mô hình đoán và vùng thật. [🔎 xem ảnh](https://www.google.com/search?tbm=isch&q=intersection+over+union+segmentation)

![IoU](images/v04_iou.png)

Trong suốt dự án, màu sắc luôn quy ước như sau: **xanh dương = đoán đúng "cao"**, **cam = báo nhầm** (*false positive*), **xanh lục = bỏ sót** (*false negative*), **xám = đúng là "không cao"**.

---

## 4. Dữ liệu

| Dữ liệu | Là gì | Dùng để làm gì |
|---|---|---|
| **MAIAC AOD** (NASA) | AOD từ vệ tinh, 1 km, 625 lượt bay, 2 mùa đông | Ảnh đầu vào và "đáp án" |
| **CAMS** (Copernicus, châu Âu) | Dự báo AOD từ mô hình khí quyển, ô 0,4° (~44 km) | Gợi ý "bức tranh lớn" ở chỗ bị mây che |
| **PM2.5** (OpenAQ) | Bụi mịn đo tại 38 trạm mặt đất | Kiểm tra chéo dưới mây thật |

### 4.1 Vùng nghiên cứu

Một ô vuông **200 × 200 km** quanh Hà Nội. Các chấm là trạm đo PM2.5; ô vuông nét đứt là kích thước một ảnh 64 × 64 km.

![Vùng nghiên cứu](../../02_core_study/figures/fig_r1_stations_map.png)

### 4.2 Pixel "hợp lệ" và pixel "mây"

MAIAC kèm theo **cờ chất lượng** (*QA flags*). Pixel **hợp lệ** (*valid*) là pixel trời quang, chất lượng tốt nhất. Pixel **mây** là pixel bị đánh dấu có mây. Bản đồ dưới cho thấy mỗi pixel được nhìn thấy bao nhiêu % số lần (trái) và AOD trung bình mỗi mùa:

![Tần suất trời quang](../../01_preliminary_analysis/figures/fig04_clear_frequency_mean_aod.png)

Theo từng ngày, chỉ vài ngày có hơn 70% diện tích quang:

![Ngày quang](../../01_preliminary_analysis/figures/fig03_daily_clear_fraction.png)

### 4.3 Hai mùa đông, ba vai trò

```mermaid
flowchart LR
    W1[Mùa 2023-24] --> TR[Huấn luyện: 5.340 ô<br/>NGOÀI vùng Hà Nội]
    W1 --> VA[Validation: 999 ca, 17 ngày<br/>TRONG vùng Hà Nội]
    W2[Mùa 2024-25] --> TE[Test: 1.419 ca, 28 ngày<br/>chỉ mở 1 lần]
```

* **Train** (huấn luyện): dữ liệu để mô hình học. Lấy từ **bên ngoài** vùng Hà Nội để mô hình không "học thuộc" chính khu vực sẽ thi.
* **Validation** (kiểm định): dùng để chỉnh ngưỡng, chọn mô hình.
* **Test** (kiểm tra cuối): **một mùa đông khác hẳn**, giữ kín cho tới lúc chấm điểm cuối cùng. [🔎 xem ảnh](https://www.google.com/search?tbm=isch&q=train+validation+test+split)

### 4.4 Dự báo CAMS

**CAMS** (*Copernicus Atmosphere Monitoring Service*) là dịch vụ của châu Âu chạy mô hình mô phỏng khí quyển toàn cầu và **dự báo** AOD. Ảnh CAMS thô (ô ~44 km) nên mượt, nhưng **phủ được cả chỗ có mây**. Nhóm dùng **bản dự báo chạy từ hôm trước** (12 giờ UTC), để chắc chắn không "nhìn trộm" số liệu vệ tinh cùng ngày. [🔎 xem ảnh](https://www.google.com/search?tbm=isch&q=CAMS+aerosol+optical+depth+forecast+map)

![CAMS vs MAIAC](../../02_core_study/figures/fig_cams_vs_maiac.png)

*CAMS bắt được hình dạng lớn nhưng thường đọc cao hơn thực tế (lệch khoảng +0,06 đến +0,08). Vì vậy các phương pháp dùng CAMS đều phải trừ đi độ lệch bằng các pixel nhìn thấy.*

### 4.5 Mức nhiễu nền (noise floor)

Terra và Aqua bay cách nhau khoảng 3 giờ. Cùng một pixel, cùng ngày, AOD của hai vệ tinh chênh trung vị **0,077**. Nghĩa là một chênh lệch nhỏ hơn 0,077 **có thể chỉ là nhiễu đo**. Con số này giúp ta hiểu một cải thiện có "đáng kể về mặt vật lý" hay không.

---

## 5. Tạo "bài kiểm tra": che mây giả lên ảnh trời quang

**Câu hỏi:** dưới mây thật thì ta **không biết đáp án**, vậy chấm điểm kiểu gì?

**Mẹo:** lấy một ô **trời quang** (biết hết đáp án), rồi **che một phần bằng hình dạng mây thật của một ngày khác** (gọi là *donor mask*, "mặt nạ hiến tặng"). Mô hình chỉ thấy phần không bị che; ta chấm trên phần bị che, nơi ta biết đáp án.

![Tạo một ca](images/n04_tao_mot_ca.png)

Từng bước trong hình:
1. **Ô trời quang** 64 × 64 km (≥ 70% pixel hợp lệ) làm **đáp án**.
2. **Hình dạng mây thật** của ngày khác (che 20–65% ô).
3. **Đầu vào:** chỉ phần nhìn thấy.
4. **CAMS:** đầu vào phụ.
5. **Chỉ chấm** các pixel bị che có đáp án, và chia theo **khoảng cách** tới pixel nhìn thấy gần nhất: **0–4 km** (dễ), **4–16 km**, **trên 16 km** (khó nhất, sâu trong lỗ).

Hình tương tự trong báo cáo:

![Tạo ca trong báo cáo](../../02_core_study/figures/fig_r2_gap_simulation.png)

**Chống rò rỉ** (*data leakage*): hình mây dùng cho train, validation và test được chia **theo ngày** thành 3 nhóm riêng, nên mô hình không bao giờ gặp lại hình mây của tập test khi học. [🔎 xem ảnh](https://www.google.com/search?tbm=isch&q=data+leakage+machine+learning)

---

## 6. Các phương pháp đơn giản (baseline)

**Baseline** (phương pháp cơ sở) là những cách đơn giản để làm mốc so sánh. Nếu mô hình xịn không hơn baseline thì chẳng có ý nghĩa gì.

| Baseline | Ý tưởng |
|---|---|
| **Nearest neighbour** (láng giềng gần nhất) | Chép giá trị pixel nhìn thấy gần nhất |
| **IDW** (*Inverse Distance Weighting*) | Trung bình có trọng số của 8 pixel nhìn thấy gần nhất; càng gần càng quan trọng (trọng số 1/d²) |
| **Time-based fill** (lấp theo thời gian) | Lấy cùng pixel ở lượt bay ngày khác (±3 ngày) |
| **Time + IDW** | Lấp theo thời gian, chỗ nào thiếu thì dùng IDW |
| **CAMS + offset** | Dự báo CAMS, cộng thêm độ lệch trung bình đo được ở các pixel nhìn thấy |
| **CAMS-anchored IDW** (IDW neo theo CAMS) | CAMS + IDW của **phần sai số** của CAMS: CAMS lo hình dạng lớn, pixel nhìn thấy lo chi tiết |

IDW hoạt động thế nào: [🔎 xem ảnh](https://www.google.com/search?tbm=isch&q=inverse+distance+weighting+interpolation)

![IDW](images/v03_idw.png)

Các baseline trên cùng một ca (đường cam = ranh giới lỗ mây):

![Baseline](images/n05_baseline.png)

---

## 7. Hai thiết kế U-Net

### 7.1 U-Net là gì?

**U-Net** là mạng nơ-ron tích chập (*CNN*) có hình chữ U, rất phổ biến cho phân vùng ảnh (ban đầu dùng cho ảnh y tế). [🔎 xem ảnh](https://www.google.com/search?tbm=isch&q=U-Net+architecture)

* **Encoder** (bộ mã hóa, nửa trái): thu nhỏ ảnh dần để "nhìn bao quát".
* **Decoder** (bộ giải mã, nửa phải): phóng to lại để "vẽ chi tiết".
* **Skip connection** (kết nối tắt): mang chi tiết từ bên trái sang bên phải để không bị mất. [🔎 xem ảnh](https://www.google.com/search?tbm=isch&q=skip+connection+neural+network)

![U-Net](images/v06_unet.png)

U-Net của nhóm có **1,95 triệu tham số**. Mỗi khối gồm 2 lớp tích chập 3×3 (*convolution*), chuẩn hóa (*batch normalization*) và hàm kích hoạt ReLU. [🔎 xem ảnh convolution](https://www.google.com/search?tbm=isch&q=convolution+3x3+kernel+animation)

### 7.2 Năm ảnh đầu vào

![Đầu vào U-Net](images/n06_dau_vao_unet.png)

1. **AOD đã che** (chỗ bị che = 0)
2. **Mặt nạ nhìn thấy** (trắng = thấy)
3. **Bản đồ IDW** (lấp sẵn bằng IDW, làm "bản nháp")
4. **CAMS + offset**
5. **Khoảng cách** tới pixel nhìn thấy gần nhất (chia 64)

### 7.3 Hai "đầu ra": đây là trọng tâm của dự án

| | **U-Net fill** (lấp rồi lọc ngưỡng) | **U-Net segment** (phân vùng trực tiếp) |
|---|---|---|
| Mạng | **giống hệt** | **giống hệt** |
| Đầu vào, dữ liệu, số epoch | **giống hệt** | **giống hệt** |
| Đầu ra | Một **phần hiệu chỉnh** (*residual*) cộng vào bản đồ IDW → AOD | Xác suất **P(cao)** cho mỗi pixel |
| Hàm mất mát (*loss*) | **L1** (sai số tuyệt đối) | **BCE** (*binary cross-entropy*) |
| Thành bản đồ cao | AOD ≥ 0,452 | P(cao) ≥ 0,34 |

[🔎 xem ảnh loss function](https://www.google.com/search?tbm=isch&q=binary+cross+entropy+vs+L1+loss)

Vì sao lại có thể khác nhau? **Mục tiêu "giá trị" chứa nhiều thông tin hơn mục tiêu "nhãn 0/1"**: nó cho mạng biết mỗi pixel **cách ngưỡng bao xa**.

![Lấp vs phân vùng](images/v05_fill_vs_segment.png)

Kết quả của hai U-Net trên ca ví dụ:

![Đầu ra U-Net](images/n07_dau_ra_unet.png)

### 7.4 Thử thách công bằng cho phân vùng

Mô hình phân vùng đầu tiên dùng **trọng số lớp dương = 10** (*positive class weight*, để bù việc lớp "cao" hiếm). Lỡ việc này làm nó yếu đi thì sao? Nhóm huấn luyện thêm 2 phiên bản (trọng số 1, và BCE + **Dice loss**) rồi **chọn bản tốt nhất** trên validation. Việc này **ưu ái** phân vùng; nếu "lấp" vẫn thắng trên test thì kết luận càng chắc. [🔎 xem ảnh Dice](https://www.google.com/search?tbm=isch&q=dice+coefficient+segmentation)

![Công bằng](../../02_core_study/figures/fig_segment_fairness_diff.png)

*Bên trái số 0 = "lấp" tốt hơn. Không phiên bản phân vùng nào thắng "lấp".*

### 7.5 Hai mô hình bổ sung

Sau khi phát hiện mây thật dày hơn nhiều (phần 11), nhóm viết luật trước rồi mới huấn luyện thêm:
* **U-Net fill (heavy):** học trên lỗ mây to (65–99%).
* **U-Net fill (CAMS base):** như trên, nhưng "bản nháp" là **CAMS-anchored IDW** thay cho IDW. **Đây hóa ra là mô hình tốt nhất.**

### 7.6 Huấn luyện

| Thiết lập | Giá trị |
|---|---|
| Dữ liệu | 5.340 ô ngoài vùng × 3 mặt nạ, xoay / lật ngẫu nhiên (*data augmentation*) |
| Epoch / batch | 20 / 64 |
| Bộ tối ưu | AdamW, learning rate 10⁻³, lịch *one-cycle* |
| Seed | 42 |
| Chọn mô hình | checkpoint có loss validation thấp nhất |
| Máy | GPU laptop Apple M1, ~28 phút / mô hình |

[🔎 xem ảnh training curve](https://www.google.com/search?tbm=isch&q=training+validation+loss+curve)

![Đường cong huấn luyện](../../02_core_study/figures/fig_training_curves.png)

*Loss train thấp hơn hẳn loss validation vì dữ liệu train ở ngoài vùng, còn validation ở trong vùng Hà Nội.*

---

## 8. Chấm điểm và thống kê

### 8.1 Chấm một ca

![Chấm điểm](images/n08_cham_diem.png)

Trên ca này CAMS-anchored IDW đạt IoU cao nhất. **Một ca chỉ là minh họa**; kết luận phải dựa trên **hàng nghìn ca**.

### 8.2 Bốn thước đo

| Thước đo | Ý nghĩa |
|---|---|
| **IoU** (chính) | Độ trùng vùng cao trong lỗ |
| **IoU dải dung sai** (*tolerance band*) | Bỏ qua pixel có AOD thật trong ±0,05 quanh ngưỡng, vì sát ngưỡng thì đúng sai chỉ là nhiễu |
| **IoU ở ngưỡng C = 0,534** | Kiểm tra lại với ngưỡng khắt khe hơn |
| **MAE** | Sai số giá trị (chỉ cho phương pháp đoán giá trị) |

### 8.3 Vì sao tính theo ngày?

Các ô cùng một ngày **giống nhau** (cùng thời tiết), nên không độc lập. Vì vậy với mỗi ngày, nhóm **gộp mọi pixel bị che** rồi tính IoU, sau đó **lấy trung bình các ngày**. Đơn vị độc lập là **ngày**.

### 8.4 Khoảng tin cậy bằng bootstrap

**Bootstrap** là cách ước lượng độ "chắc chắn" của một con số: **bốc lại ngẫu nhiên các ngày (có lặp lại) 2.000 lần**, mỗi lần tính lại trung bình, rồi lấy khoảng chứa 95% giá trị ở giữa. Đó là **khoảng tin cậy 95%** (*95% confidence interval*, CI). [🔎 xem ảnh](https://www.google.com/search?tbm=isch&q=bootstrap+confidence+interval+resampling)

![Bootstrap](images/v07_bootstrap.png)

### 8.5 Luật "thắng / thua / hòa" theo cặp

Để so A với B, nhóm tính **hiệu A − B cho từng ngày** (so theo cặp, *paired*), rồi lấy CI bằng bootstrap:

![Kết luận theo cặp](images/v08_ket_luan_theo_cap.png)

Luật này được **chốt từ giai đoạn 1 (phân tích sơ bộ)**, trước khi có kết quả.

---

## 9. Quy trình trung thực

Trong nghiên cứu ML, rất dễ **vô tình gian lận**: thử nhiều lần trên test rồi chọn kết quả đẹp. Nhóm chặn việc đó bằng quy trình **"chốt trước, kiểm tra sau"** (tương tự *pre-registration*, đăng ký trước). [🔎 xem ảnh](https://www.google.com/search?tbm=isch&q=preregistration+research+workflow)

![Quy trình](images/v10_quy_trinh.png)

* Mọi ngưỡng, luật quyết định và cài đặt được ghi vào file `frozen_config.json`.
* Ngày 18/12, nhóm **đóng băng** (*freeze*): ghi **mã băm SHA-256** (*hash*, "dấu vân tay" của file) của 8 script, 6 mô hình và 8 file dữ liệu. [🔎 xem ảnh hash](https://www.google.com/search?tbm=isch&q=SHA-256+hash+fingerprint+file)
* Script test **tự kiểm tra lại mọi mã băm**. Chỉ cần sửa một byte là nó từ chối chạy.
* Ngày 19/12, **mở tập test đúng một lần**, có ghi nhật ký (`results/test_opened.json`).

---

## 10. Kết quả Q1: lấp hay phân vùng?

### 10.1 Trên validation (mùa 2023-24, có tham gia chỉnh ngưỡng nên hơi "lạc quan")

Notebook demo chấm lại toàn bộ 999 ca. Trên Apple M1 với môi trường khóa (`requirements-lock.txt`), các giá trị tổng (mọi khoảng cách) khớp với bảng đã lưu tới 4 chữ số thập phân và không verdict nào đổi (`traced_numbers_darwin_arm64.csv`). Trong một lần chạy lại trên Linux x86_64 CPU (không ghi lại phiên bản thư viện), IoU tổng lệch tối đa khoảng 0,0012, baseline nearest neighbour lệch nhiều hơn (IoU band 0,59 so với 0,65) và 5 + 7 verdict sát biên đổi. Nguyên nhân có thể (chưa tách riêng để kiểm tra) là thứ tự giữa các pixel cách đều nhau và khác biệt số học dấu phẩy động giữa các nền tảng:

![Kết quả validation](images/n09_ket_qua_validation.png)

### 10.2 Trên test (mùa 2024-25, giữ kín, chỉ mở 1 lần)

| Phương pháp | MAE ↓ | IoU ↑ |
|---|---:|---:|
| IDW | 0,0359 | 0,728 |
| CAMS-anchored IDW | 0,0350 | 0,733 |
| U-Net fill (lấp rồi lọc ngưỡng) | 0,0335 | 0,734 |
| U-Net segment (phân vùng trực tiếp) | – | 0,728 |
| **U-Net fill (CAMS base)** | **0,0331** | **0,739** |
| *Đoán bừa "chỗ nào cũng cao"* | – | *≈ 0,49* |

IoU bỏ những ngày không có điểm "cao" nào ở cả đáp án lẫn dự đoán, và bỏ riêng cho từng phương pháp: các phương pháp không gian dùng 26/28 ngày, time-based dùng 28. Giá trị 0,49 tính trên 26 ngày đó (cả 28 ngày: 0,46).

So theo cặp:
* **Segment − Fill = −0,006 [−0,010; −0,003] → "lấp" thắng** (validation: −0,013). Nhỏ nhưng chắc chắn, dù phân vùng đã được ưu ái.
* **CAMS base − IDW = +0,011 → thắng**; **CAMS base − CAMS-anchored IDW = +0,007 → thắng**. Đây là phương pháp duy nhất thắng cả hai.
* U-Net fill − IDW = +0,006 → **hòa** (trên validation là thắng +0,028): **validation đã lạc quan**.

![Validation vs test](../../02_core_study/figures/fig_t2_val_vs_test.png)

*Xám = validation, đen = test. Mọi hiệu ứng đều nhỏ đi trên test.*

### 10.3 Càng sâu trong lỗ càng khó

![Theo khoảng cách](../../02_core_study/figures/fig_t3_test_by_distance.png)

*Trên 16 km, hai phương pháp có nền CAMS có sai số thấp nhất: ở xa pixel nhìn thấy, chỉ dự báo mới cho được "bức tranh lớn".*

💡 **Về mặt vật lý:** mọi cải thiện MAE so với IDW đều ≤ 0,012, **nhỏ hơn nhiều so với mức nhiễu 0,077**. Có ý nghĩa thống kê, nhưng nhỏ về ý nghĩa thực tế.

---

## 11. Kết quả Q2: khi gặp mây thật

### 11.1 Mây thật "được ăn cả, ngã về không"

Nhóm trượt một cửa sổ 64 × 64 km khắp vùng, qua mọi lượt bay, và đo tỉ lệ mây:

![Tần suất mây](images/n10_tan_suat_may.png)

| Tỉ lệ mây | < 20% | **20–65% (kiểu benchmark)** | 65–90% | 90–99% | **≥ 99% (che kín)** |
|---|---:|---:|---:|---:|---:|
| Mùa 2023-24 | 8,7% | **2,5%** | 3,0% | 5,3% | **80,5%** |
| Mùa 2024-25 | 12,8% | **7,8%** | 5,5% | 5,7% | **68,1%** |

👉 Kiểu "che một phần" mà mọi benchmark hay dùng **rất hiếm**. Ví dụ ở từng mức:

![Ví dụ mây](../../02_core_study/figures/fig_r3_cloud_occurrence.png)

Một lượt bay có mây thật điển hình tại trạm đo: 97% bị che, pixel nhìn thấy gần nhất cách 31 km.

![Trạm dưới mây](../../02_core_study/figures/fig_r7_station_cloud.png)

### 11.2 Thử với hình mây thật ở mức dày dần

![Một ô dưới mây dày dần](../../02_core_study/figures/fig_r4_real_cloud_levels.png)

*Cùng một ô bị mây thật che 20–65%, 65–90%, 90–99%: mây càng dày, mọi bản đồ càng sai.*

![IoU theo mức mây, test](../../02_core_study/figures/fig_t1_cloud_scenarios_test.png)

* Trung bình, các phương pháp học máy cao hơn IDW ở mọi mức và U-Net fill có MAE thấp hơn, nhưng vài chênh lệch IoU là **hòa**. Mọi phương pháp đều kém đi khi mây dày lên.
* Ở mọi mức mây thật, **"lấp" và "phân vùng" hòa nhau**: lợi thế ở Q1 chỉ đúng với kiểu lỗ của benchmark.
* **Khi che kín 100%**, chỉ các phương pháp không cần pixel nhìn thấy chạy được; tốt nhất là CAMS thô, IoU 0,506 trên test, **hòa với đoán bừa "chỗ nào cũng cao"** (0,497 trên cùng 26 ngày; chênh +0,008 [−0,027; +0,041]). Trên validation, CAMS cao hơn rõ: 0,161 so với 0,087 (12 ngày). Nếu tính ngày có hợp rỗng là IoU = 1 thay vì bỏ: test 0,541 so với 0,462 (chênh +0,079 [−0,005; +0,191], khoảng vẫn chứa 0), validation 0,408 so với 0,062 (chênh +0,346 [+0,154; +0,575]). Phép so này được làm sau (post-hoc).

### 11.3 Vì sao U-Net bỏ sót khi mây rất dày?

![Làm phẳng](images/v09_lam_phang.png)

Loss L1 khiến mạng, khi không chắc, đoán gần "mức giữa", nên **sai số trung bình nhỏ nhưng đỉnh cao bị cắt**. Hình thật trên validation:

![Làm phẳng thật](../../02_core_study/figures/fig_r5_smoothing.png)

---

## 12. Kết quả Q3: kiểm tra bằng trạm đo PM2.5

**PM2.5** là bụi mịn có đường kính < 2,5 µm, đo tại trạm mặt đất. Ý tưởng: dưới mây thật không có đáp án AOD, nhưng **trạm dưới đất vẫn đo**. Nếu AOD lấp tốt thì nó phải "đi cùng chiều" với PM2.5. [🔎 xem ảnh](https://www.google.com/search?tbm=isch&q=PM2.5+monitoring+station)

Trước hết phải qua một **"cổng"** (*gate*, luật đặt trước): khi trời quang, AOD có thật sự đi cùng PM2.5 không? Đo bằng **hệ số Spearman r** (tương quan thứ hạng), cần r ≥ 0,3. [🔎 xem ảnh](https://www.google.com/search?tbm=isch&q=spearman+correlation+scatter+plot)

| Mùa | r khi trời quang | Cổng |
|---|---|---|
| 2023-24 | −0,10 (chỉ 55 cặp) | ❌ không qua: mạng trạm Hà Nội mới hoạt động từ cuối tháng 1/2024 |
| 2024-25 | **0,58** (385 cặp) | ✅ qua |

![PM2.5 validation](../../02_core_study/figures/fig_r6_pm25.png)

![PM2.5 test](../../02_core_study/figures/fig_t4_pm25_test.png)

Dưới mây thật (mùa test), AOD lấp của **mọi** phương pháp tương quan với PM2.5 ở r ≈ 0,58–0,64 trên 206 lượt bay (time-based fill: 0,55 trên 158 lượt có giá trị), và **mọi so sánh với IDW đều hòa** (time-based fill không có phép so cặp). Kết luận: phép lấp **không bị "trôi"** dưới mây thật, nhưng PM2.5 **không đủ tinh** để xếp hạng các phương pháp.

---

## 13. Ý nghĩa, hạn chế và bài học

### 13.1 Dùng công cụ nào cho bầu trời nào

| Độ che mây | Tần suất | Nên dùng |
|---|---|---|
| 20–65% | 3–8% | U-Net fill hoặc U-Net fill (CAMS base) |
| 65–99% | 8–11% | U-Net fill (CAMS base) hoặc CAMS-anchored IDW |
| 100% | 68–81% | Trên test, phương pháp tốt nhất (CAMS thô) **không rõ có hơn** đoán "chỗ nào cũng cao": bản đồ nên ghi "không đáng tin" |

### 13.2 Bài học chính

1. **Hỏi đúng câu hỏi:** chấm bản đồ "vùng cao" khác với chấm sai số giá trị.
2. **Đoán giá trị rồi lọc ngưỡng** tốt hơn đoán nhãn trực tiếp một chút, vì giá trị mang nhiều thông tin hơn.
3. **Dự báo vật lý (CAMS) + học sâu** là cặp đôi tốt nhất, nhất là ở sâu trong lỗ.
4. **Benchmark phải giống thực tế:** đo xem điều kiện thật trông thế nào trước khi tin vào benchmark.
5. **Validation luôn lạc quan:** chỉ tập test giữ kín và mở một lần mới cho con số đáng tin.

### 13.3 Hạn chế

* "Đáp án" cũng là số đo vệ tinh, có nhiễu.
* Hai mùa đông rất khác nhau về độ mờ.
* Ít ngày độc lập (17 và 28), nên CI rộng.
* Lỗ mây "dày" để huấn luyện được nới rộng từ hình thật, chưa phải mây dày thật.
* Chỉ một thành phố, một mùa, một loại vệ tinh.

---

## 14. Code nằm ở đâu, chạy thế nào

```mermaid
flowchart LR
    D[data/: MAIAC + CAMS] --> N1[notebook phân tích sơ bộ:<br/>ngưỡng, chia dữ liệu,<br/>danh sách ca]
    N1 --> S04[04: tạo mẫu] --> S05[05: huấn luyện U-Net] --> S10[10: chấm điểm]
    S10 --> R[(results/)]
    D --> S13[13: mây thật] --> R
    R --> P[figures/]
```

| Muốn… | Làm |
|---|---|
| Xem từng bước có hình | Mở `notebooks/demo_end_to_end.ipynb`, chạy hết (≈ 3 phút) |
| Chấm lại validation | `cd 02_core_study && python 02_map_cams.py && python 04_build_cases.py && python 10_evaluate_test.py --split val` → in **ALL MATCH** (cho phép lệch 0,0006, nên dòng này không có nghĩa là kết quả giống từng chữ số) |
| Biết script nào làm gì | [docs/07_code_map.md](../07_code_map.md) |
| Chạy lại toàn bộ | [docs/06_reproduce.md](../06_reproduce.md) |

Cài đặt:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Không bao giờ** đưa API key vào code hay repo. Key nằm trong `~/.openaq_key`, `~/.cdsapirc`, `~/.netrc` trên máy của mình.

Hình của tài liệu này được vẽ bởi [`docs/vi/make_figures.py`](make_figures.py).

---

## 15. Phụ lục: bảng thuật ngữ

| Thuật ngữ | Nghĩa tiếng Việt | Xem ảnh |
|---|---|---|
| AOD (*Aerosol Optical Depth*) | Độ dày quang học sol khí: mức bụi / khói chặn ánh sáng | [🔎](https://www.google.com/search?tbm=isch&q=aerosol+optical+depth+map) |
| MODIS / Terra / Aqua | Cảm biến và hai vệ tinh của NASA | [🔎](https://www.google.com/search?tbm=isch&q=MODIS+Terra+Aqua+satellite) |
| MAIAC | Thuật toán tạo AOD 1 km từ MODIS | [🔎](https://www.google.com/search?tbm=isch&q=MAIAC+AOD+MODIS) |
| CAMS | Dịch vụ dự báo khí quyển Copernicus (châu Âu) | [🔎](https://www.google.com/search?tbm=isch&q=CAMS+atmosphere+forecast+aerosol) |
| PM2.5 | Bụi mịn đường kính < 2,5 µm | [🔎](https://www.google.com/search?tbm=isch&q=PM2.5+particle+size+comparison) |
| Pixel | Một ô của ảnh; ở đây 1 km × 1 km | [🔎](https://www.google.com/search?tbm=isch&q=pixel+grid+image) |
| Threshold (ngưỡng) | Mức để chia "cao / không cao" | [🔎](https://www.google.com/search?tbm=isch&q=image+thresholding) |
| Binary mask (mặt nạ nhị phân) | Ảnh 2 giá trị 0/1 | [🔎](https://www.google.com/search?tbm=isch&q=binary+mask+image) |
| Semantic segmentation (phân vùng ngữ nghĩa) | Gán nhãn cho từng pixel | [🔎](https://www.google.com/search?tbm=isch&q=semantic+segmentation) |
| Inpainting / gap filling (lấp lỗ) | Điền phần ảnh bị thiếu | [🔎](https://www.google.com/search?tbm=isch&q=image+inpainting+examples) |
| Cloud removal (xóa mây) | Lấp phần ảnh vệ tinh bị mây che | [🔎](https://www.google.com/search?tbm=isch&q=satellite+image+cloud+removal) |
| Donor mask (mặt nạ hiến tặng) | Hình mây thật của ngày khác, dùng để tạo lỗ | – |
| IDW | Nội suy trọng số nghịch đảo khoảng cách | [🔎](https://www.google.com/search?tbm=isch&q=inverse+distance+weighting) |
| Baseline (phương pháp cơ sở) | Cách đơn giản để làm mốc so sánh | – |
| CNN (mạng tích chập) | Mạng nơ-ron xử lý ảnh bằng các bộ lọc trượt | [🔎](https://www.google.com/search?tbm=isch&q=convolutional+neural+network+diagram) |
| Convolution (tích chập) | Phép "trượt bộ lọc" trên ảnh | [🔎](https://www.google.com/search?tbm=isch&q=convolution+operation+animation) |
| U-Net | Mạng hình chữ U cho phân vùng ảnh | [🔎](https://www.google.com/search?tbm=isch&q=U-Net+architecture) |
| Encoder / Decoder | Nửa thu nhỏ / nửa phóng to của U-Net | [🔎](https://www.google.com/search?tbm=isch&q=encoder+decoder+network) |
| Skip connection (kết nối tắt) | Cầu nối mang chi tiết từ encoder sang decoder | [🔎](https://www.google.com/search?tbm=isch&q=unet+skip+connections) |
| Batch normalization | Chuẩn hóa giá trị trong mạng để học ổn định | [🔎](https://www.google.com/search?tbm=isch&q=batch+normalization) |
| ReLU | Hàm kích hoạt: giữ số dương, số âm thành 0 | [🔎](https://www.google.com/search?tbm=isch&q=ReLU+activation+function) |
| Residual (phần dư / hiệu chỉnh) | Phần mạng cộng thêm vào bản nháp | [🔎](https://www.google.com/search?tbm=isch&q=residual+learning) |
| Head (đầu ra) | Lớp cuối quyết định mạng xuất ra gì | – |
| Loss function (hàm mất mát) | Con số đo mạng sai bao nhiêu, mạng học để giảm nó | [🔎](https://www.google.com/search?tbm=isch&q=loss+function+gradient+descent) |
| L1 loss / MAE | Sai số tuyệt đối trung bình | [🔎](https://www.google.com/search?tbm=isch&q=L1+loss+absolute+error) |
| BCE (*binary cross-entropy*) | Loss cho bài toán 2 lớp | [🔎](https://www.google.com/search?tbm=isch&q=binary+cross+entropy+loss+curve) |
| Dice loss | Loss dựa trên độ trùng vùng | [🔎](https://www.google.com/search?tbm=isch&q=dice+loss+segmentation) |
| Positive class weight | Trọng số tăng tầm quan trọng của lớp hiếm | – |
| Sigmoid / P(cao) | Hàm biến số bất kỳ thành xác suất 0–1 | [🔎](https://www.google.com/search?tbm=isch&q=sigmoid+function) |
| Epoch / batch | Một lượt học hết dữ liệu / một nhóm mẫu học cùng lúc | [🔎](https://www.google.com/search?tbm=isch&q=epoch+batch+iteration) |
| AdamW / learning rate | Thuật toán tối ưu / bước học | [🔎](https://www.google.com/search?tbm=isch&q=learning+rate+gradient+descent) |
| Data augmentation | Xoay, lật ảnh để có thêm dữ liệu học | [🔎](https://www.google.com/search?tbm=isch&q=data+augmentation+rotation+flip) |
| Checkpoint | File lưu trọng số mô hình | – |
| Train / validation / test | Dữ liệu học / dữ liệu chỉnh / dữ liệu thi cuối | [🔎](https://www.google.com/search?tbm=isch&q=train+validation+test+split) |
| Overfitting (quá khớp) | Học thuộc dữ liệu học, kém trên dữ liệu mới | [🔎](https://www.google.com/search?tbm=isch&q=overfitting+underfitting) |
| Data leakage (rò rỉ dữ liệu) | Mô hình vô tình "thấy" thông tin của tập test | [🔎](https://www.google.com/search?tbm=isch&q=data+leakage+machine+learning) |
| IoU | Tỉ lệ giao trên hợp | [🔎](https://www.google.com/search?tbm=isch&q=intersection+over+union) |
| Precision / recall | Tỉ lệ báo "cao" đúng / tỉ lệ vùng cao thật được tìm thấy | [🔎](https://www.google.com/search?tbm=isch&q=precision+recall+diagram) |
| False positive / false negative | Báo nhầm / bỏ sót | [🔎](https://www.google.com/search?tbm=isch&q=confusion+matrix) |
| Percentile (phân vị) | Giá trị mà x% dữ liệu nằm dưới nó | [🔎](https://www.google.com/search?tbm=isch&q=percentile+distribution) |
| Bootstrap | Bốc lại mẫu nhiều lần để đo độ dao động | [🔎](https://www.google.com/search?tbm=isch&q=bootstrap+resampling) |
| Confidence interval (CI, khoảng tin cậy) | Khoảng có khả năng chứa giá trị thật | [🔎](https://www.google.com/search?tbm=isch&q=confidence+interval+error+bars) |
| Paired comparison (so sánh theo cặp) | So A và B trên cùng từng ngày | – |
| Spearman r | Tương quan thứ hạng (−1 đến 1) | [🔎](https://www.google.com/search?tbm=isch&q=spearman+rank+correlation) |
| Noise floor (mức nhiễu nền) | Mức chênh tự nhiên giữa hai lần đo (0,077) | – |
| Pre-registration (đăng ký trước) | Ghi luật trước khi thấy kết quả | [🔎](https://www.google.com/search?tbm=isch&q=preregistration+science) |
| Freeze (đóng băng) | Chốt mọi thiết lập trước khi test | – |
| SHA-256 hash (mã băm) | "Dấu vân tay" của file; đổi 1 byte là đổi mã | [🔎](https://www.google.com/search?tbm=isch&q=SHA-256+hash+function) |
