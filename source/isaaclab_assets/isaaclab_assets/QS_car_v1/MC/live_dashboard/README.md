# Dashboard QCar Recovery trên Jetson

Dashboard chạy CPU với NumPy và Python 3.6 trở lên. Checkpoint `model_499.npz` là bản xuất Actor từ `qcar_recovery/2026-12-05_11-45-24_recovery_original_rewards/model_499.pt`. Thư mục trên Jetson có bản `deploy_model.py` tương thích Python 3.6 và dùng lại `../qcar_keyboard_control.py` để gọi gateway.

## Mở phiên đo

Đỗ xe ở khu vực trống, kết thúc điều khiển tay và dừng các tiến trình SLAM chạy trực tiếp từ terminal nếu có. Mở hai terminal trên Jetson.

Terminal 1 mở phiên thu cảm biến. Phiên này tạm dừng các service QCar đang chạy để chỉ có một driver cho mỗi thiết bị. Giữ xe đứng yên khoảng 10 giây để gyro hiệu chuẩn.

```bash
cd ~/reinforment_leanrning/live_dashboard
sudo bash sensors.sh --take-over
```

Terminal 2 mở web ở chế độ quan sát.

```bash
cd ~/reinforment_leanrning/live_dashboard
python3 dashboard.py
```

Nếu Jetson thiếu NumPy, cài gói `python3-numpy` cho Python hệ thống. Web lắng nghe loopback cổng 8077. Nếu xem trên máy tính khác, mở SSH tunnel từ máy tính đó rồi mở **http://127.0.0.1:8077**.

```bash
ssh -N -L 8077:127.0.0.1:8077 nvidia@192.168.2.33
```

## Dữ liệu và chạy Actor

- Đồ thị LiDAR hiển thị điểm thô trong giới hạn hiển thị 5 m và các ô đã xử lý. Tab **LiDAR thô** và JSON tải xuống giữ cả điểm ngoài giới hạn hiển thị. `scan_id` là mã lô SDK, một lô có thể thiếu một số hướng. Bin trống giữ giá trị 0 theo adapter của checkpoint.
- Tab **Encoder + IMU thô** hiển thị telemetry native và mẫu HIL thô do firmware ghi ra CSV. File thô có bộ đệm nên có thể hiện chậm hơn telemetry. Actor dùng tốc độ và gyro Z đã lọc từ telemetry.
- Tab **Actor · 189** hiển thị vector thực tế trước bước chuẩn hóa theo thống kê của mạng. Nhấn **Tải JSON** để lưu dữ liệu và lệnh ở khung hình hiện tại.
- Nhấn **Chạy thử Actor** để xem dự đoán với dữ liệu thật. Phiên chạy thử chỉ dùng lệnh dự đoán làm lịch sử nội bộ.
- Khi đã kiểm chứng dữ liệu, dừng web và mở lại bằng `python3 dashboard.py --enable-drive`. Nhấn **Chạy trên xe**, nhập PIN và xác nhận khu vực trống. Chế độ thử giới hạn vận tốc đặt ở 0,10 m/s theo cả hai chiều và thời gian ở 20 giây. Lệnh lái vẫn liên tục.
- **Dừng**, hết thời gian, mất heartbeat từ trình duyệt, mất mẫu cảm biến mới hoặc mất quyền gateway đều kết thúc phiên. IMU bù lái qua firmware khi xe chạy. Góc servo hiển thị là lệnh, còn vị trí bánh thực tế cần phép đo riêng.
- Phiên thử hiện kết thúc bằng nút Dừng hoặc các điều kiện giám sát trên. Logic bàn giao cho planner sau khi quay đầu chưa được nối.

Để kết thúc, bấm **Dừng**, thoát dashboard và bấm Ctrl+C ở terminal thu cảm biến. Launcher khôi phục các service nó đã tạm dừng. File HIL thô nằm trong `/run/qcar-rl-dashboard/raw_board.csv` đến phiên kế tiếp hoặc khi Jetson khởi động lại.
