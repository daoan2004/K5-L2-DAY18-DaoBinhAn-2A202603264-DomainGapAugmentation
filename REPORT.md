# Báo cáo Day 18

Mã số: 2A202603264

Level: L2

Link fork GitHub: https://github.com/daoan2004/K5-L2L3-DAY18-DaoBinhAn-2A202603264-DomainGapAugmentation

Nơi train và thiết bị (CPU/GPU): máy cá nhân Windows, Python 3.12.10, NVIDIA GeForce RTX 3050 6GB Laptop GPU; PyTorch 2.11.0+cu128, Ultralytics 8.4.214.

## 1. Dữ liệu và rà nhãn

Bài lab có 30 ảnh thật để train và 24 ảnh thật để so sánh các cấu hình. Nhãn được kiểm tra và chỉnh sửa trước khi train. Sau khi xuất nhãn, tập train có 136 box car và 12 box person; tập đánh giá có 105 box car và 24 box person. Nhãn của ảnh mô phỏng được giữ nguyên.

Kết quả từ lệnh `labels` như sau:

| Bộ ảnh | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|
| test_real | 123 | 4 | 2 | 16 |
| real_train | 144 | 0 | 4 | 33 |

Một lỗi khá rõ là ở `r019.jpg`: phần nắp ca-pô của xe gắn camera bị nhận nhầm thành car. Ở `r029.jpg`, một số chữ trên biển Google cũng bị đóng box thành xe. Những box này được xóa. Trong ảnh train `r058.jpg`, hai người qua đường bị thiếu nhãn được bổ sung, đồng thời sửa một box đang thiếu phần thân trên. Ảnh `r064.jpg` được thêm box cho phần xe xuất hiện ở mép phải.

Các trường hợp khó hơn nằm ở người bị che mặt hoặc đi cùng xe đạp. Với `r024.jpg`, box cần bao gồm cả vùng đầu đã che danh tính và phần cơ thể nhìn thấy. Ở `r071.jpg`, vùng phóng to cho thấy người đi bộ cầm túi nên vẫn giữ nhãn person; còn người ngồi trên xe đạp ở `r073.jpg` được bỏ theo quy tắc của bài.

Thống kê trên dùng cách ghép box theo IoU của công cụ, nên một box sửa nhiều có thể được tính thành thêm và xóa. Công cụ cũng bỏ các box có diện tích dưới 144 pixel². Có thể xem lại [ảnh nhãn test](results/test_labels.jpg), [ảnh nhãn train](results/train_labels.jpg) và [ghi chú từng ảnh](results/label_review.csv). Cả bảy lượt chạy dùng cùng bộ nhãn đã chốt; ảnh test chỉ phục vụ đánh giá, không dùng để train hay lấy màu tham chiếu.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 73.2

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 45.0 | 60.6 | 29.4 | 82.5 |
| synth_only | 24.1 | 37.5 | 10.8 | 97.3 |

Hai baseline cho kết quả khác nhau khá rõ. `real_only` đạt 45,0 AP50 trên ảnh thật, còn `synth_only` chỉ đạt 24,1 dù điểm trên ảnh mô phỏng lên tới 97,3. Domain gap của `synth_only` là 97,3 − 24,1 = **73,2 điểm AP50**. Như vậy, học tốt trên ảnh mô phỏng chưa đủ để phát hiện tốt trên ảnh thật.

Trong [ảnh bỏ sót của synth_only](results/synth_only_misses.jpg), xe tải bên trái `r011.jpg` không được phát hiện, trong khi xe con phía trước được tìm thấy. Xe tải vẫn thuộc lớp car theo quy tắc gán nhãn. Phần thân dưới của xe khá tối và hình dáng khác xe con, nên đây có thể là một trường hợp khó với mô hình.

Ảnh thật có bóng cây, ngược sáng, xe che nhau và nhiều vật nhỏ. Người trong ảnh còn có vùng che danh tính. Trong các ảnh CARLA đã xem, người thường đứng tách nền hơn, còn ánh sáng và bề mặt mang đặc trưng của cảnh mô phỏng. Những khác biệt này có thể góp phần tạo ra domain gap, nhưng hai lượt baseline chưa đủ để xác định riêng ảnh hưởng của từng yếu tố.

## 3. Quá trình thử nghiệm

Các lượt thử giữ `iterations=400`, `imgsz=480`, `freeze=10` và `seed=0`. Bốn cấu hình đầu lần lượt thay lượng synthetic, thêm lật ngang rồi thêm mosaic. Sau đó có thêm một nhánh lọc synthetic ban ngày. Số bước train thực tế được làm tròn theo epoch theo cách chạy của lab. Không chỉnh sửa công cụ train, hai baseline hoặc `scripts/augment.py`.

Synthetic được lọc bằng `min_car=1` và `min_person=1` để mỗi ảnh được chọn có cả xe và người. Có 231 ảnh đáp ứng điều kiện này. Hai lượt trộn dùng 200 và 100 ảnh synthetic, cùng với 30 ảnh thật (`real=1`). Với cùng seed, nhóm 100 ảnh là tập con của nhóm 200 ảnh. Cách lọc này giúp có dữ liệu cho cả hai lớp, nhưng cũng bỏ các ảnh không có đủ hai lớp nên có thể làm lệch phân bố dữ liệu.

**mix200:** Thử thêm 200 ảnh synthetic với kỳ vọng dữ liệu đa dạng hơn sẽ giúp mô hình nhận diện ảnh thật tốt hơn. Kết quả đạt **47,4 AP50**, tăng 2,4 điểm so với `real_only`. Tuy nhiên, AP50 car tăng từ 60,6 lên 67,7 còn person giảm từ 29,4 xuống 27,1. Vì vậy, lượt tiếp theo giảm lượng synthetic để xem tỷ lệ ảnh thật cao hơn có giúp lớp person không. Xem [ảnh batch](results/mix200_batch.jpg) và [ảnh bỏ sót](results/mix200_misses.jpg).

**mix100:** Giảm synthetic xuống 100 ảnh, giữ các thông số còn lại. AP50 thật đạt **50,7**, cao hơn `mix200` 3,3 điểm. AP50 person tăng lên 36,6, dù car giảm nhẹ còn 64,8. Trong hai lượng đã thử, 100 ảnh cho kết quả chung tốt hơn nên được dùng làm nền cho các lượt augmentation. Xem [ảnh batch](results/mix100_batch.jpg) và [ảnh bỏ sót](results/mix100_misses.jpg).

**mix100_flip:** Thêm lật ngang với `fliplr=0.5`, nhằm tăng sự đa dạng về hướng xuất hiện của vật thể. AP50 đạt **50,0**, giảm 0,7 điểm so với `mix100`. Mức chênh này nhỏ trên bộ 24 ảnh, nên chưa thể kết luận lật ngang luôn làm kết quả kém đi; trong lượt chạy này, nó chưa đem lại cải thiện. Lượt sau giữ cấu hình này và thêm mosaic để đo tác động bổ sung của phép ghép ảnh. Xem [ảnh batch](results/mix100_flip_batch.jpg) và [ảnh bỏ sót](results/mix100_flip_misses.jpg).

**mix100_mosaic:** Thêm `mosaic=0.5` vào `mix100_flip`, với kỳ vọng cảnh ghép và thay đổi vị trí vật thể sẽ giúp mô hình học đa dạng hơn. Kết quả đạt **55,0 AP50**, tăng 5,0 điểm so với lượt lật ngang. AP50 person đạt 43,6, cao nhất trong các lượt đã chạy. Đây là cấu hình được giữ lại để chọn ở cuối bài. Xem [ảnh batch](results/mix100_mosaic_batch.jpg) và [ảnh bỏ sót](results/mix100_mosaic_misses.jpg).

**mix100_day:** Vì bộ train thật là cảnh ban ngày, thử thêm bộ lọc `night=0` từ cấu hình `mix100`, không dùng lật hay mosaic. Sau lọc còn 116 ảnh, lấy 100 ảnh bằng cùng seed. Kết quả chỉ đạt **42,9 AP50**, thấp hơn `mix100` 7,8 điểm, nên không chọn bộ lọc này. Kết quả cũng chưa chứng minh ảnh đêm là nguyên nhân giúp mô hình tốt hơn, vì khi lọc thì các ảnh được lấy vào cũng thay đổi. Xem [ảnh batch](results/mix100_day_batch.jpg) và [ảnh bỏ sót](results/mix100_day_misses.jpg).

Ảnh batch cũng cho thấy các phép biến đổi đã được áp dụng. Ở `mix100_flip_batch.jpg`, ảnh `r046.jpg` đổi bên trái/phải và box xe đi theo vị trí mới. Trong `mix100_mosaic_batch.jpg`, có đường ghép giữa các cảnh và người bị cắt một phần ở mép trên; box được cắt theo phần còn nhìn thấy. Vật thể vẫn nhận ra được, nhưng cảnh ghép có chỗ kém tự nhiên. Vì thế, việc xem ảnh sau biến đổi vẫn cần thiết dù cấu hình đó cho điểm tốt hơn.

Tất cả các lượt đều dùng `offline={}`, nên không tạo thêm bản sao offline. Riêng `mix100_mosaic` chạy 24 epoch và tắt mosaic ở 5 epoch cuối theo quy trình của lab.

## 4. Kết quả và kết luận

Bảng dưới lấy từ `python scripts/lab.py compare`. AP50 thật là trung bình AP50 của hai lớp car và person. Recall và precision được tính ở ngưỡng tin cậy 0,25, còn AP50 được tính từ đường precision–recall theo cách của công cụ lab.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 45.0 | 60.6 | 29.4 | 51.2 | 68.8 | 82.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 24.1 | 37.5 | 10.8 | 23.3 | 69.8 | 97.3 |
| mix100_mosaic | 30+100+0 | 400 | 480 | 10 | 55.0 | 66.3 | 43.6 | 51.2 | 69.5 | 99.5 |
| mix100 | 30+100+0 | 400 | 480 | 10 | 50.7 | 64.8 | 36.6 | 55.8 | 72.7 | 99.7 |
| mix100_flip | 30+100+0 | 400 | 480 | 10 | 50.0 | 66.2 | 33.7 | 54.3 | 75.3 | 100.0 |
| mix200 | 30+200+0 | 400 | 480 | 10 | 47.4 | 67.7 | 27.1 | 51.9 | 76.1 | 99.7 |
| mix100_day | 30+100+0 | 400 | 480 | 10 | 42.9 | 63.0 | 22.8 | 51.2 | 73.3 | 99.8 |

Cấu hình được chọn là **[mix100_mosaic](experiments/mix100_mosaic.json)**, đạt **55,0 AP50 trên ảnh thật**, tăng **10,0 điểm** so với `real_only`. Kết quả này cho thấy trộn dữ liệu và dùng augmentation phù hợp có thể giúp cải thiện mô hình. Tuy vậy, không phải thêm nhiều synthetic hơn hay chọn cảnh gần giống ảnh thật hơn đều cho điểm tốt hơn: `mix200` kém `mix100`, còn `mix100_day` thấp hơn cả baseline ảnh thật.

Trong [ảnh bỏ sót của cấu hình được chọn](results/mix100_mosaic_misses.jpg), xe tải ở `r011.jpg` đã được tìm thấy, trong khi `synth_only` bỏ sót xe này. Tuy nhiên, hai người qua đường ở `r024.jpg` vẫn chưa được phát hiện đúng theo ngưỡng tin cậy 0,25 và IoU 0,5. Mô hình tốt hơn về điểm chung nhưng vẫn còn những trường hợp khó.

Hạn chế lớn nhất là dùng cùng 24 ảnh thật để so và chọn qua nhiều cấu hình. Cấu hình tốt nhất trên nhóm ảnh này chưa chắc tốt tương tự trên ảnh mới. Mỗi cấu hình cũng chỉ chạy một seed, nên chưa biết kết quả dao động bao nhiêu nếu đổi cách lấy mẫu hoặc chạy lại. Bộ train thật nhỏ, nhất là lớp person chỉ có 12 box, cũng khiến việc học lớp này khó hơn.

Vì vậy, mức tăng 10,0 điểm ở đây chỉ là kết quả trên tập so cấu hình của bài. Để đánh giá khả năng dùng trên dữ liệu mới, cần thử thêm seed và một tập ảnh độc lập. Chưa có kết quả trên tập chấm riêng của Coach để kết luận về phần điểm cải thiện đó.

Các file cấu hình, dự đoán và ảnh minh họa được giữ trong repo để đối chiếu. Phần chữ của trường `note` từng bị mất dấu khi ghi qua PowerShell và đã được sửa lại UTF-8; [nhật ký sửa ghi chú](results/metadata_corrections.csv) giữ cả bản cũ. Việc sửa này không thay tham số train hay số liệu. Trọng số và log đầy đủ được giữ trên máy trong `work/`.
