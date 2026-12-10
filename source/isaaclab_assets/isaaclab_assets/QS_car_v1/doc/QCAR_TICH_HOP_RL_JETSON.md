# Tích hợp QCar Recovery RL với Jetson

Khảo sát ngày 05/12/2026 trên bản source `/home/nvidia/ground_control_station_2027` của Jetson `192.168.2.23`, đọc qua SFTP. Đã đối chiếu hai unit systemd, gateway, firmware, pipeline SLAM/NMPC và adapter Actor hiện có. Kiểm thử trong ghi chú này chạy trên máy dev với bản sao source. Trạng thái dịch vụ, phiên bản binary đang chạy và đáp ứng của xe thật vẫn cần xác nhận tại xe.

## Đường gửi lệnh

Dùng **gateway điều khiển cổng 8088** làm đầu vào tầng cao của RL. Đây là đường mà NMPC hiện dùng. Actor hoặc bộ điều phối gửi setpoint qua HTTP cục bộ, gateway quản lý quyền điều khiển, rồi firmware thực hiện điều khiển tốc độ và servo.

```text
LiDAR + encoder + gyro ──> frame Recovery 189 chiều ──> Actor ở 10 Hz
Actor [v, delta] ──> bộ điều phối ──> gateway HTTP 8088
gateway ──> command.txt [monotonic_s, vx, wz_joystick]
firmware io teleop ──> điều khiển vòng kín tốc độ và hướng ──> Quanser HIL
```

Unit `qcar-phone.service` chạy `/usr/bin/python3 -B -u control/server.py --enable-drive --binary …/firmware/bin/io`. Gateway sinh một thư mục tạm theo phiên, ghi dòng lệnh bằng thay file nguyên tử và khởi chạy binary duy nhất ở chế độ `teleop`. Firmware ghi motor qua PWM kênh 0 và servo qua kênh other 1000. Ghép RL vào giao diện gateway để giữ cùng cơ chế `arm`, `stop` và watchdog của hệ đang dùng. [Unit gateway](/run/user/1000/gvfs/sftp:host=192.168.2.23/etc/systemd/system/qcar-phone.service:8) · [Gateway](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/control/server.py:131) · [HIL](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/firmware/io.cpp:236)

### API tầng cao đã có

Từ Jetson, NMPC gọi `http://127.0.0.1:8088` qua HTTP. Bộ điều phối RL có thể dùng cùng giao thức. `POST /api/pair` nhận khóa ghép do người vận hành cung cấp và trả token phiên. Header của các request điều khiển gồm `X-QCar-Token`, `X-QCar-Client` và `Content-Type: application/json`. Khi gửi `Origin`, giá trị phải khớp `http://` + header `Host`. Endpoint ghép bắt buộc có Origin hợp lệ. Client ID giữ ổn định trong một phiên và khác ID của NMPC hoặc điện thoại. [Xác thực và API HTTP](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/control/server.py:217) · [Client NMPC](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/nmpc/main.cpp:73)

| API | Hành vi đọc từ source |
|---|---|
| `GET /api/status` | Trả `ready`, `armed`, `estop` và telemetry gần nhất. |
| `POST /api/arm` | Cấp quyền cho client nếu driver sẵn sàng, e-stop đã nhả và quyền đang rảnh hoặc thuộc client đó. Ghi lệnh 0 và khởi tạo lại sequence. |
| `POST /api/command` | Payload có `vx`, `wz`, `sequence`. Hai giá trị phải hữu hạn, `abs(vx) <= 1.0` và sequence tăng nghiêm ngặt. Chỉ owner được gửi. |
| `POST /api/stop` | Ghi `vx=0,wz=0` và thu hồi quyền. Stop từ client đã xác thực có hiệu lực kể cả khi client đó không phải owner. |
| `POST /api/estop` | Dừng và chốt e-stop. `reset` chỉ nhả chốt khi đã disarm. |

Gateway thu hồi quyền sau **250 ms** không có lệnh mới, hoặc khi kiểm tra status mà telemetry native đã cũ hơn **300 ms**. Firmware kiểm tra tuổi dòng lệnh tối đa **300 ms** và dùng lệnh 0 khi dòng không hợp lệ. Watchdog HIL được cấu hình **250 ms**. Bên RL cần kiểm tra sensor và tuổi kết quả suy luận trước mỗi lần gửi. Nếu có thread phát lệnh nhanh hơn Actor, thread đó chỉ được phát kết quả còn hạn. Đây là cách `Lease` của NMPC đang làm với nhịp gửi danh nghĩa 35 ms và thời hạn kết quả 250 ms. [Timeout, quyền điều khiển và clamp](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/control/server.py:41) · [Lease NMPC](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/nmpc/main.cpp:80) · [Watchdog HIL](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/firmware/io.cpp:260)

## Đổi đầu ra Actor sang lệnh gateway

`deploy_model.py` xuất `linear_velocity_mps` và `steering_angle_rad`. Gọi hai giá trị đã qua giới hạn phía bộ điều phối là `v` và `delta`. Gateway dùng wheelbase **0,256 m**, giới hạn lái danh nghĩa **π/6 − 0,04 rad** và tốc độ ảo **0,20 m/s** khi `abs(v) < 0,04 m/s`.

```python
# Chuyển setpoint trên giấy hoặc trong dry-run cục bộ.
delta_limit = math.pi / 6 - 0.04
delta = max(-delta_limit, min(delta_limit, delta))
steering_speed = abs(v) if abs(v) >= 0.04 else 0.20
vx_payload = v
wz_payload = steering_speed * math.tan(delta) / 0.256
```

Điểm quan trọng là **giữ dấu của `delta` trong `wz_payload` ở cả tiến và lùi**. Firmware dùng `wz_payload` để tính góc lái danh nghĩa, sau đó tự đảo dấu yaw-rate mục tiêu khi `vx < 0`. Công thức `v * tan(delta) / L` trong NMPC hiện tương thích với các lệnh tiến của solver. Nếu dùng biểu thức đó cho RL khi lùi, góc lái danh nghĩa sẽ đổi sai dấu. Khi dừng vì lỗi, gửi cặp 0 và nhả quyền qua `stop`. `vx=0` kèm `wz≠0` là lệnh xem trước góc lái tại chỗ, servo vẫn có thể quay. [Góc lái danh nghĩa và đảo dấu khi lùi](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/firmware/io.cpp:160) · [NMPC chỉ chấp nhận vận tốc tiến](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/nmpc/solver.hpp:41)

Ví dụ tính cục bộ với `delta=+0,20 rad`:

| `vx` (m/s) | `wz` gửi gateway (rad/s) | Yaw-rate mục tiêu nội bộ firmware (rad/s) |
|---:|---:|---:|
| +0,10 | +0,07918 | +0,07918 |
| −0,10 | +0,07918 | −0,07918 |
| −0,02 | +0,15837 | −0,15837, giá trị quy đổi theo tốc độ ảo |

Firmware cộng trim **−0,04 rad**, bù yaw theo phản hồi và áp polarity servo. `servo_rad` là đầu ra lệnh đã qua các biến đổi này. Kênh steering của Actor cần góc lái ảo đã giới hạn ở bước trước. Khi bộ điều phối kẹp thêm action, lịch sử observation cần phản ánh lệnh chuẩn hóa và setpoint danh nghĩa thực sự được chấp nhận thay vì giữ action trước khi kẹp. Firmware còn giới hạn tốc độ thay đổi setpoint **0,30 m/s²**, chờ hạ tốc khi đổi chiều, lọc tốc độ và gyro với hằng số **0,08 s**. Giới hạn của gateway là phạm vi chấp nhận đầu vào. Mức vận tốc thử RL cần xác định theo đo chiều lái và khoảng dừng của xe. [Phản hồi tốc độ, trim, polarity và telemetry](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/firmware/io.cpp:183) · [Profile lọc](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/firmware/io.cpp:140) · [Adapter Actor hiện tại](../MC/deploy_model.py)

## Nguồn cảm biến cho Actor

| Tín hiệu | Nguồn phù hợp | Điều cần giữ đúng |
|---|---|---|
| LiDAR 180 bin | Luồng CSV của `io lidar`, gom theo `scan_id` và dùng `host_ns` của lô. | `theta_body = -(heading_rad - 1.714923639134896)`. Chia bin 2°, chọn mẫu gần nhất có quality ≥ 1, bin thiếu bằng 0, bão hòa gần ở 0,20 m và xa ở 5 m theo adapter. Dùng khoảng cách từ tâm LiDAR. |
| Encoder có dấu và gyro Z | Một bản sao stdout của driver `io teleop`, lấy `host_ns,vx_m_s,wz_rad_s` từ hàng telemetry. | Hai giá trị đã qua lọc và gyro đã trừ bias. Tích phân gyro theo timestamp sensor, đặt lại yaw tương đối khi bắt đầu mỗi lượt Recovery. Không trừ bias lần hai. |
| `scan_age_s` và `board_age_s` | Timestamp mẫu và thời gian monotonic của **cùng Jetson**. | Adapter hiện yêu cầu LiDAR ≤ 0,18 s và board ≤ 0,10 s. Khi inference ở máy dev, tính tuổi ở Jetson và tính cả trễ truyền hoặc dùng đồng hồ đã đồng bộ. |
| Lệnh trước đó | Lịch sử của bộ điều phối RL. | Hai action chuẩn hóa đã gửi, cộng góc lái ảo thực sự dùng ở lượt trước. Xóa lịch sử và đặt lại yaw tương đối ở lúc nhận quyền Recovery. |

Firmware phát LiDAR theo lô SDK, mỗi lô dùng cùng timestamp lúc nhận. Độ phủ của lô thật cần đo lại, nhịp nhận lô chưa xác định nhịp quay cơ học. LiDAR actor dùng scan body-frame, bỏ qua việc dịch điểm về trục sau như SLAM. `/api/status` có `vx,wz,duty,servo` nhưng telemetry trả về thiếu timestamp của mẫu HIL, nên phù hợp để xem trạng thái hơn là cấp trực tiếp `board_age_s`. `/run/qcar-odometry.csv` xuất xấp xỉ mỗi 70 ms và yaw tích phân có điều kiện theo vận tốc. `/pose.json` là pose trong hệ map có hiệu chỉnh ICP, phục vụ lập kế hoạch và bàn giao. [CSV LiDAR](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/firmware/io.cpp:299) · [Telemetry gateway](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/control/server.py:165) · [Pose SLAM](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/slam/server.py:74) · [Extrinsic LiDAR](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/slam/extrinsics.json:1)

### Khoảng trống tích hợp live

Unit SLAM khởi chạy `slam/server.py` với đường dẫn driver. Server tự mở `io lidar` và chuyển các lô vào C++ SLAM; HTTP 8089 hiện phục vụ pose, bản đồ và navigation. Muốn SLAM và RL chạy đồng thời, cần **chia luồng của một driver LiDAR**. Tương tự, ưu tiên dùng chung luồng native `teleop` cho encoder/gyro để firmware giữ một phiên HIL. `io board` là mode đọc riêng để thu log khi bố trí thử nghiệm cho phép. `QCAR_SENSOR_LOG` ghi log thô nhưng firmware chưa flush file theo từng mẫu, vì vậy tail file này chưa đáp ứng nguồn live có deadline 0,10 s. [Unit SLAM](/run/user/1000/gvfs/sftp:host=192.168.2.23/etc/systemd/system/qcar-slam-map.service:9) · [API và tiến trình LiDAR](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/slam/server.py:64) · [Raw log firmware](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/firmware/io.cpp:103)

Một phương án triển khai riêng là tạo wrapper driver ở bước sau. Gateway đã có tham số `--binary`; SLAM có `--driver`. Wrapper gọi đúng binary `io` hiện có, chuyển tiếp stdout nguyên trạng cho dịch vụ gốc và sao một nhánh sang bộ gom frame RL. Nhánh RL dùng bộ đệm giới hạn, bỏ mẫu cũ nếu bên đọc chậm và giữ nguyên timestamp. Phương án này giữ được source firmware, gateway và SLAM. Việc đổi đường khởi chạy dịch vụ để trỏ vào wrapper cần thực hiện trong một phiên thử được phép dừng và khởi động lại dịch vụ. Với cấu hình đang đọc, bước khả thi ngay trên máy dev là replay log và kiểm tra bộ chuyển setpoint offline.

Jetson dùng **Ubuntu 18.04.5**, unit gọi `/usr/bin/python3` và mount có `/usr/bin/python3.6`. `deploy_model.py` hiện dùng các tính năng Python mới hơn. Bản xuất `.npz` loại bỏ phụ thuộc PyTorch, nhưng vẫn cần runtime tương thích. Có thể chạy Actor trên máy dev và đặt relay có watchdog trên Jetson, hoặc chuẩn bị runtime Python phù hợp biệt lập trên Jetson khi triển khai sau. Khảo sát chưa xác minh runtime Python/NumPy ngoài các đường dẫn hệ thống đã thấy. [Bản xuất Actor và hợp đồng JSONL](../MC/deploy_model.py)

## Chuyển quyền giữa NMPC và RL

1. **NMPC sở hữu điều khiển khi đang bám đường.** Planner hiện chỉ tìm quỹ đạo tiến. Xét Recovery khi pose và cảm biến còn mới, xe đã dừng, và lỗi thực sự liên quan đến tư thế hoặc khả năng đi tiếp. Lỗi map cũ, pose thiếu, cảm biến mất hoặc e-stop cần đi vào trạng thái dừng.
2. **Thu hồi quyền cũ trước khi arm RL.** Giữ lại đích, hủy lần chạy navigation và chờ tiến trình NMPC kết thúc; xác nhận gateway đã disarm. `/nav/stop` đặt cờ hủy, dừng process và xóa route cũ. Cần tránh để `Navigation.watch` tự khởi chạy lại NMPC trong lúc RL giữ quyền. Destructor của NMPC cũng gửi `stop`, nên phải chờ việc dọn tiến trình xong trước khi nhận lease mới.
3. **RL điều chỉnh tư thế trong giới hạn.** Lấy frame LiDAR và board còn hạn, reset yaw thao tác và action history, rồi gửi setpoint qua cùng gateway. Bộ điều phối kiểm tra hành lang chuyển động và vùng chưa quan sát bằng dữ liệu hiện tại. Khi quá thời gian, mất cảm biến, mất lease hoặc e-stop, gửi 0 rồi dừng. Checkpoint `model_499.pt` còn thất bại ở B01 và B02 trong đánh giá Isaac Lab, vì vậy thành công trong mô phỏng cần được đọc theo từng cảnh.
4. **Lập lại đường từ pose mới trước khi trả quyền.** Sau khi xe đã ổn định, planner kiểm tra lại đường tới đích cũ trên pose và map mới. Nếu có đường hợp lệ, dừng RL, nhả lease và khởi động lại NMPC với route mới. Tiêu chí nội bộ trong môi trường Isaac Lab dùng hình học mô phỏng. Trên xe, quyết định bàn giao cần dựa vào khả năng lập đường và kiểm tra khoảng trống thực tế.

[NMPC khi lỗi hoặc thoát tiến trình](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/nmpc/main.cpp:122) · [Navigation stop, replan và retry](/run/user/1000/gvfs/sftp:host=192.168.2.23/home/nvidia/ground_control_station_2027/slam/navigation.py:89) · [Kết quả đánh giá Recovery](QCAR_RECOVERY.md)

## Đã kiểm tra và bước kiểm chứng trên xe

- Đã chạy mock cục bộ từ đúng lớp `Controller` đọc qua SFTP với thư mục lệnh tạm trên máy dev. Xác nhận chỉ một owner được arm, sequence trùng làm disarm, hết hạn sau 0,25 s ghi 0, e-stop chặn arm, clamp góc lái và phép đổi dấu khi tiến/lùi/tốc độ ảo.
- Khi có bản ghi đồng bộ từ đúng Jetson, dùng replay để so đủ 189 kênh đầu vào với adapter hiện tại, xác nhận dấu encoder/gyro, tuổi scan và hành vi lúc mất frame. Có thể tách inference ở chế độ shadow để chỉ ghi các lệnh dự kiến.
- Trước khi cấp quyền chạy RL trên xe, kiểm chứng zero-output, stop, mất kết nối, đổi hướng lái khi tiến/lùi và khoảng dừng trong điều kiện thử có người vận hành. Không suy ra tốc độ an toàn từ giới hạn nhận lệnh của firmware.

Khảo sát này chưa kết nối endpoint điều khiển hoặc chạy lệnh trên Jetson. Mọi thao tác với Jetson trong lượt này là đọc source và metadata qua SFTP.
