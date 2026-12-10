# Đối chiếu cảm biến QCar thật và Isaac Lab

## Phạm vi và nguồn

Workspace trên xe là `/home/nvidia/railab_qcar_ws`. Đã đọc toàn bộ `HUONG_DAN_DOC_CAM_BIEN_QCAR.md` và đối chiếu các đường dẫn thực thi trong `README.md`, `slam/sensors.py`, `slam/slam.py`, `slam/extrinsics.json`, `firmware/io.cpp` và `control/server.py`. Các số liệu lịch sử trong [QCAR_DU_LIEU_CAM_BIEN.txt](QCAR_DU_LIEU_CAM_BIEN.txt) lấy từ CSV có sẵn trong thư mục home của xe và `qcar_runs`.

Mount GVFS đọc được file. SSH không tương tác tới `nvidia@192.168.2.29` báo từ chối xác thực. HTTP cổng 8088 trả trang điều khiển, API trạng thái yêu cầu phiên xác thực và cổng 8089 từ chối kết nối. CPU máy dev là x86_64, còn `firmware/bin/io` là binary ARM64 và cần thiết bị trên xe. Phiên khảo sát chỉ đọc source và log cũ. Việc đọc mới cần chạy trên terminal của QCar.

## Hướng triển khai đã chọn

- **LiDAR mô phỏng.** Giữ 180 tia ở bước góc 2°, giới hạn 5 m và tần số 10 Hz. Giữ mỗi vòng đủ 180 lần raycast, kể cả khi một tia không gặp vật cản. Quy đổi các lô LiDAR thật thành observation 180 ô góc là công việc của adapter trên xe khi triển khai. Các đề xuất tái hiện bin thiếu, jitter và độ trễ LiDAR ở phần dưới được lưu để tham khảo.
- **Encoder mô phỏng.** Tạo một kênh đếm tương đương HIL từ tốc độ có dấu trung bình của hai bánh sau. Tích lũy thành count theo hệ số firmware 145.250 count/m, lấy mẫu theo đồng hồ sensor, tính vận tốc từ chênh count có xử lý vòng 24 bit và dt thực. Kiểm tra scale và dấu bằng log đẩy tiến/lùi theo quãng đường đã đo.
- **IMU mô phỏng.** Dùng gyro Z trong hệ thân xe, mô hình bias theo phiên và nhiễu theo log đứng yên. Tính yaw tương đối theo dt sensor, hiệu chỉnh bias riêng với việc đặt mốc yaw khi bắt đầu thao tác.
- **Nguồn tham chiếu ban đầu.** Log `io board` cho encoder và gyro thô khoảng 100 Hz, phù hợp với cách cập nhật sensor hiện tại của mô phỏng. Khi Actor lấy tín hiệu từ teleop, dùng profile gần 50 Hz và low-pass 80 ms để khớp với nguồn thật.
- **Hợp đồng của Actor.** Giữ encoder 1 chiều, gyro Z 1 chiều, yaw tương đối sin/cos 2 chiều và tổng 188 chiều. Đánh giá lại checkpoint sau khi đổi tín hiệu encoder và IMU.

Encoder đã được nối vào scene qua [rear_encoder.py](../sensors/rear_encoder.py) và được lấy mẫu mỗi physics step, tương đương 100 Hz ở cấu hình hiện tại. [heading_imu.py](../sensors/heading_imu.py) dùng profile ban đầu với độ lệch chuẩn nhiễu gyro Z 0,067 rad/s từ log tĩnh. Bias mỗi phiên lấy ngẫu nhiên trong khoảng −0,011 đến −0,003 rad/s, với sai số hiệu chuẩn mô phỏng theo trung bình 500 mẫu. Đây là tham số ban đầu từ log cũ, có thể chỉnh trong cấu hình sau khi thu lại dữ liệu. Reset episode đặt lại bộ đếm encoder và yaw tương đối của từng môi trường, giữ hiệu chuẩn gyro theo phiên.

## Dữ liệu policy cần trên xe

| Đầu vào actor | Kích thước | Nguồn đề xuất trên xe |
|---|---:|---|
| Khoảng cách LiDAR theo góc thân xe | 180 | `io lidar` → đổi góc, chia bin 2°, giới hạn 5 m, chia 5 |
| Vận tốc có dấu | 1 | Encoder HIL kênh 0, đổi count sang m/s hoặc dùng vận tốc encoder do firmware đọc |
| Gyro Z thân xe | 1 | IMU HIL kênh 3002, hiệu chỉnh trục và bias |
| Yaw tương đối, sin và cos | 2 | Tích phân gyro đã xử lý từ mốc bắt đầu thao tác |
| Lệnh đánh lái ảo | 1 | Lịch sử setpoint, radian theo quy ước thân xe |
| Action trước | 2 | Action chuẩn hóa đã gửi ở bước policy trước |
| Scan ready | 1 | Trạng thái đã có bản quét chính sách đủ điều kiện |

Tổng 188 chiều. Accelerometer hữu ích để kiểm tra hướng lắp và độ nghiêng, ngoài vector đầu vào hiện có. Firmware có tiện ích depth 640 × 480, 30 FPS, lưu frame mét float32, nhưng pipeline quay đầu hiện chỉ cần LiDAR, IMU, encoder và lịch sử lệnh. Thông tin pose và joint thật của mô phỏng thuộc Critic và reward. Tín hiệu va chạm PhysX thuộc phần đánh giá và không phải kênh phần cứng đã xác nhận.

## LiDAR

- Firmware mở RPLIDAR trên cổng serial, baud 115200, chế độ khoảng ngắn và đọc tối đa 4096 mẫu mỗi lần gọi SDK. Mỗi dòng có `host_ns,scan_id,heading_rad,distance_m,quality`. Các điểm trong cùng lô dùng timestamp lúc host nhận, còn parser `groupby` chỉ trả lô sau khi thấy dòng của lô tiếp theo hoặc EOF.
- Log cũ cho khoảng cách giữa lô trung vị **47–48 ms** (khoảng **21 lô/s**), trung vị **192 điểm/lô**, vùng phủ thô trung vị khoảng **354–356°** và **132–139/180 bin** có mẫu thô. Sau lọc quality, khoảng 0,20–5 m, chỉ còn trung vị **105–119 bin** trong các cảnh đã lưu. Đây là nhịp lô SDK. Thời gian một vòng cơ học, tuổi từng tia, và tỷ lệ không phản hồi do riêng thiết bị còn cần đo. Tỷ lệ bin rỗng còn phụ thuộc vật cản, hướng nhìn và cách chia bin.
- `scan_to_xy` dùng `theta_body = -(heading_rad - 1.714923639134896)`, X tiến, Y trái. Trong mẫu `lidar_front_target.csv`, 99,61% chênh góc thô liên tiếp sau xử lý vòng là dương, tương ứng thứ tự thời gian theo góc thân xe gần như giảm dần. Cách chuẩn hóa này cần thực hiện trước khi chia bin.
- Extrinsic trong `extrinsics.json` đặt gốc giữa trục sau và offset `(0.11538, -0.00045, 0.12814) m`. Mô phỏng đang dùng gốc base với offset `(-0.01227, -0.00045, 0.16152) m`. Quy đổi qua trục sau ở `(-0.127632, 0, 0.03338) m` trong base mô phỏng cho offset `(0.115362, -0.00045, 0.12814) m`. Hai bộ số phù hợp trong sai số làm tròn. Extrinsic phần cứng lấy từ mô hình xacro và giả định gốc link gần tâm quét.
- Giao diện 8089 dùng `scan_to_xy` với vùng 0,20–8 m và quality ≥ 1, xuất XY sau dịch gốc về trục sau. Actor đang nhận khoảng cách đo từ tâm LiDAR, với max 5 m. Dùng CSV hoặc raw reader để dựng observation đo từ tâm LiDAR. Pose từ 8089 là odometry 8088 mới nhất được chấp nhận dưới 0,6 s, chưa nội suy về timestamp của LiDAR.

### Tham khảo khi dựng adapter LiDAR trên xe

1. Trong [rotating_lidar.py](../sensors/rotating_lidar.py), giữ tensor 180 bin xuất theo góc thân xe, bin 0 hướng trước. Tách thứ tự quét theo thời gian khỏi thứ tự bin. Có thể dùng `scan_direction=-1` khi bật profile phần cứng đã kiểm tra. Góc raw 1,7149 rad thuộc phép đổi của driver thực; tia mô phỏng đã biểu diễn theo thân xe, vì vậy áp góc raw lên tia mô phỏng sẽ xoay sai hình học.
2. Quy định chung cho adapter và simulation. Quấn góc về 360°, làm tròn tới bin gần nhất 2° theo modulo, chọn phản hồi hợp lệ gần nhất trong mỗi bin. Giữ metadata nội bộ để phân biệt tia quá gần, quá xa, trả về không hợp lệ và bin không hề được lấy mẫu. Giá trị ngoài tầm xa hữu dụng bão hòa ở 5 m; cách mã hóa bin thiếu và tia quá gần cần kiểm tra bằng replay và thống nhất với quy ước của checkpoint. Mô phỏng hiện đặt no-hit là 5 m, hit dưới 0,15 m bão hòa tại ngưỡng gần với mask invalid, và dropout bật bằng cấu hình mới cho giá trị 0. Profile phần cứng nên đánh giá ngưỡng gần 0,20 m dựa trên log và test vật cản sát xe.
3. Định nghĩa chính sách gom lô và phát scan policy tại 10 Hz trong [qcar_v1_env_cfg.py](../qcar_v1_env_cfg.py). Giữ timestamp, tuổi, coverage và sequence theo bản quét đã ghép; bật `scan_ready` khi đã thu đủ cửa sổ theo quy tắc chọn. Thêm jitter, delay công bố và mask thiếu theo replay. Sự kiện quan sát trong bản mô phỏng có timestamp từng bin, nhưng phía SDK thực cần tránh suy diễn deskew chính xác nếu chỉ có timestamp lô. Giữ 5 m và 180 bin để dùng cùng cấu trúc policy. Mô hình hiện giả định 10 vòng/s, 18 tia mỗi physics step 10 ms, không nhiễu/dropout mặc định. Khi đổi cách phát scan, cần đối chiếu cách reward và success xử lý scan cũ hoặc thiếu trong [task_state.py](../mdp/task_state.py).

## Encoder và IMU

- `io board` đọc **một** encoder HIL kênh 0 và các kênh gyro 3000–3002 và gia tốc 4000–4002. Timestamp là monotonic sau lần đọc HIL. Chu kỳ danh nghĩa 10 ms; trung vị log **10,113 ms**. `sensors.py` unwrap chênh count 24 bit và dùng **145.250 count/m**. Cần đo lại dấu tiến/lùi và quãng đường hai chiều theo mốc thực.
- Nhánh teleop đọc vận tốc encoder kênh 14000 (count/s) và gyro Z kênh 3002, khoảng 20 ms/vòng. Firmware hiệu chuẩn gyro bằng 500 mẫu khi đứng yên, từ chối hiệu chuẩn nếu encoder di chuyển hoặc bias giữa hai nửa lệch trên 0,01 rad/s. Teleop lọc vận tốc và gyro đã trừ bias bằng hệ số `alpha=dt/(0.08+dt)`. Nếu `QCAR_SENSOR_LOG` đã được cấu hình cho tiến trình, firmware có thể lưu thêm velocity count/s và gz thô.
- Mẫu encoder không đổi trong 1.179 điểm của `angle_calibration.NAkVLk` có gz trung bình **−0,01065 rad/s** và độ lệch chuẩn **0,06710 rad/s**. Hai cửa sổ đứng yên khác cho gz trung bình khoảng −0,003 rad/s và độ lệch chuẩn **0,064–0,066 rad/s**. Các giá trị này mô tả log cũ và thiên lệch giữa phiên. Hướng yaw cần kiểm tra bằng quay trái/phải có nhãn. Gia tốc Z quanh +g khi đứng thẳng, đơn vị m/s².
- Odometry thô trong `sensors.py` tích phân gyro Z trừ bias theo hình thang và dùng encoder đã unwrap. Gateway 8088 xuất pose mới khoảng 70 ms trở lên, tích phân từ vận tốc lọc khi `abs(vx)>0.005`. Yaw pose gateway vì vậy có thể bỏ qua chuyển động quay tại chỗ hoặc ở tốc độ rất thấp. Head gyro của policy phù hợp hơn với tích phân gyro tương đối từ mốc thao tác.

### Đề xuất sửa mô phỏng

1. Trong [observations.py](../mdp/observations.py), mô phỏng **một** encoder ảo tương đương kênh HIL. Dùng vận tốc có dấu từ hai bánh sau làm đầu vào mô hình encoder, tích lũy độ dịch chuyển, lượng tử hóa theo count/m, unwrap và tính vận tốc theo timestamp. Có thể đặt buffer sampled riêng và giữ term observation hiện có làm bộ đọc. Chọn profile raw khoảng 100 Hz hoặc profile controller khoảng 50 Hz kèm low-pass 80 ms, tương ứng đúng nguồn dùng khi triển khai. Reset count tham chiếu, timestamp và filter theo từng env, tránh xung tốc độ sau reset. Số count cao và độ phân giải vận tốc phụ thuộc thời gian lấy mẫu.
2. Trong [heading_imu.py](../sensors/heading_imu.py), thêm profile trục lắp, bias theo phiên, nhiễu sample, và tích phân yaw theo dt sensor. Fit off-axis/noise từ các đoạn đứng yên và fit scale/sign bằng góc quay biết trước. Dùng trapezoid nếu triển khai sẽ dùng `integrate_odometry`; áp chung bộ lọc nếu nguồn triển khai là gyro teleop đã lọc. Reset yaw thao tác riêng với hiệu chuẩn bias. Bias của xe thật thuộc phiên driver và offset yaw thuộc mốc bắt đầu thao tác.
3. Đồng bộ policy bằng các mẫu timestamp monotonic, theo dõi tuổi LiDAR, tuổi board và lỗi quá hạn. `QCarSensors.frames(max_gap_s=0.1)` dùng mẫu board kẹp trước/sau scan, có thể lặp một phần dữ liệu giữa các frame. Dedupe theo timestamp khi tích phân. So replay từng feature theo đúng thứ tự 188 chiều trước khi fine-tune policy.

## Lệnh lái ảnh hưởng Sim-to-Real

Kênh steering của Actor là lệnh góc ảo, không có bằng chứng driver hiện xuất góc lái đo thực tế. `servo_rad` là lệnh xuất đã áp polarity, còn trim servo teleop mặc định −0,04 rad. Gateway nhận `vx,wz`, dùng wheelbase 0,256 m và tốc độ tham chiếu `abs(vx)` hoặc 0,20 m/s khi dưới 0,04 m/s. Firmware đảo dấu mục tiêu yaw khi lùi để giữ chiều đánh lái theo joystick. Sim dùng wheelbase đo USD 0,25725 m và nhận speed, góc lái ảo. Khi thiết kế adapter, so clamp, trim, quy ước dấu và độ trễ ở cấp setpoint. Đặc biệt, firmware giới hạn độ dốc tốc độ lệnh khoảng **0,30 m/s²** và chờ hạ tốc trước khi đổi chiều. Cần đo độ trễ giảm tốc, đảo chiều và đánh lái trước khi đưa các đặc tính này vào [actions.py](../mdp/actions.py). Giữ quy ước đơn vị và hành vi cũ khi profile chưa được bật.

## Thu thêm log trên terminal QCar

Chạy khi xe đứng yên và đã kết thúc phiên điều khiển tay. Kiểm tra dịch vụ trước, dừng tiến trình `slam.py` đang chạy tay bằng Ctrl+C. Khi người vận hành cho phép tạm ngắt các dịch vụ đang giữ board/LiDAR, dùng lệnh trong tài liệu để dừng `qcar-phone.service`, `railab-slam-python.service` và `qcar-slam-map.service` đang hoạt động. Hai lệnh dưới gọi mode đọc của binary hiện có. Nếu lấy cả hai luồng cùng thời gian, chạy mỗi lệnh ở một terminal và dùng cùng thư mục log.

```bash
cd /home/nvidia/railab_qcar_ws
mkdir -p ~/qcar_sensor_capture
sudo timeout -s INT 30s stdbuf -oL ./firmware/bin/io board \
  > ~/qcar_sensor_capture/board_still.csv \
  2> ~/qcar_sensor_capture/board_still.err
```

```bash
cd /home/nvidia/railab_qcar_ws
mkdir -p ~/qcar_sensor_capture
sudo timeout -s INT 30s stdbuf -oL ./firmware/bin/io lidar \
  > ~/qcar_sensor_capture/lidar_front.csv \
  2> ~/qcar_sensor_capture/lidar_front.err
```

`timeout` bình thường trả 124 khi hết thời lượng. Kiểm tra vài dòng đầu CSV và file stderr. Sau khi driver đọc đã thoát, khôi phục đúng các dịch vụ đã dừng nếu cần quay lại điều khiển tay.

| Phép đo còn thiếu | Cách thu và đặt tên |
|---|---|
| Bias và sample rate lặp lại | Board để yên 30 s, 2–3 phiên; ghi nhiệt độ hoặc thời gian từ lúc bật nếu có |
| Encoder scale và dấu | Dùng mode board, đẩy tay thẳng tiến và lùi theo vạch 1 m, tách `board_forward_1m.csv` và `board_reverse_1m.csv` |
| IMU yaw sign và scale | Dùng mode board, xoay tay trái và phải một góc đã đánh dấu, tách `board_left_90deg.csv` và `board_right_90deg.csv` |
| LiDAR zero và vùng gần | Đặt mục tiêu ở trước, trái, phải; đo độ xa theo tâm LiDAR, ghi nhãn hướng, vật liệu và cự ly. Thu thêm layout chữ U ở tư thế tương tự bài mô phỏng |
| Tương quan lúc chuyển động | Chạy đồng thời board và LiDAR cùng phiên khi đẩy tay qua đoạn có vật cản. Giữ nguyên timestamp, scan ID và CSV raw |
| Đáp ứng điều khiển | Nếu đã có phiên teleop bình thường được giám sát và log sẵn, gửi `velocity.csv` hoặc raw controller log, kèm mô tả thời điểm tiến, dừng và lùi |

Gửi CSV và stderr kèm một file TXT mô tả từng phép đo, mốc khoảng cách, hướng và tên file. Các bước trên lưu file dữ liệu và không cần chỉnh source trên xe.
