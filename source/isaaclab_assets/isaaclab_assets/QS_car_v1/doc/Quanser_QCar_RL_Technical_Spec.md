# Quanser QCar — Đặc tả cấu hình robot, cảm biến và action cho Isaac Lab

**Mục đích:** Tài liệu yêu cầu kỹ thuật để Codex triển khai, kiểm tra và tích hợp các module vào dự án RL hiện có.

**Phạm vi:** Robot configuration, Custom Rotating LiDAR, IMU, Encoder và Custom Ackermann Action. Chưa triển khai reward, termination theo nhiệm vụ, curriculum hoặc huấn luyện PPO hoàn chỉnh ở bước này.

**Nguồn:** Các quyết định đã thống nhất trong trao đổi với người dùng và file `Quanser_car.usda` đã được kiểm tra trực tiếp. Các tham số đánh dấu `TBD` hoặc "thử nghiệm" chưa phải thông số phần cứng được xác nhận.

---

## 1. Mục tiêu và các quyết định đã chốt

Train PPO cho xe Quanser tự quay đầu trong không gian hẹp (ngõ cụt có vật cản trước, trái, phải và lối ra phía sau). Xe phải học phối hợp tiến, lùi, dừng và đánh lái để đưa đầu xe về phía lối ra, tránh va chạm. Không lập trình sẵn chuỗi thao tác quay đầu cho policy.

```text
                Tường trước
        +-----------------------+
        |          ^            |
        |        [QCar]         |
 Tường  |                       | Tường
 trái   |                       | phải
        |                       |
        +                       +
                 Lối ra
```

| Thành phần | Quyết định |
|---|---|
| Simulation | Isaac Sim + Isaac Lab |
| RL | PPO |
| Cơ cấu lái | Ackermann; hai joint đánh lái trong mô phỏng, một servo trên xe thực theo mô tả người dùng |
| LiDAR | Custom Rotating LiDAR, raycast bằng NVIDIA Warp/GPU |
| LiDAR scan | 360°, 2°/điểm, 180 điểm/vòng, quét tuần tự |
| IMU | Sử dụng sensor có sẵn của Isaac Lab |
| Encoder | Lấy trạng thái quay bánh, ước lượng vận tốc xe |
| Camera RGB/Depth | Không sử dụng |
| SLAM | Không bắt buộc ở giai đoạn này |
| Action | Custom Ackermann Action: Linear Velocity + Steering Angle |
| Action dimension | 2 |
| Actuator | ImplicitActuator giai đoạn đầu; không custom PID/effort ngay |
| Hướng triển khai | Sim-to-Real, xử lý theo batch GPU, nhiều env song song |

## 2. Robot configuration

### 2.1. Thông tin đọc trực tiếp từ `Quanser_car.usda`

- `defaultPrim = "QCar"`, root `/QCar`, `metersPerUnit = 1`, `upAxis = "Z"`.
- Các variant đang chọn: `Physics = "PhysX"`, `Robot = "Robot"`, `Sensor = "Sensors"`.
- USD chính là một lớp override có các payload/reference sau:
  - `./configuration/qcar_physics.usd` (variant PhysX).
  - `./configuration/qcar_base.usd` (variant Physics=None).
  - `./configuration/qcar_robot.usd` (variant Robot).
  - `./configuration/qcar_sensor.usd` (variant Sensors).
- Tên prim thân xe khai báo trong file là **`base`**, không phải `base_link`. Tên prim cảm biến là `lidar`. Cần kiểm tra composed Stage và đường dẫn thực sau spawn.
- Các prim khác: `hubfl`, `hubfr`, `wheelfl`, `wheelfr`, `wheelrl`, `wheelrr`, `joints`.

| Joint khai báo trong USD | Vai trò dự kiến | Lệnh điều khiển |
|---|---|---|
| `base_hubfl_joint` | Góc lái trước trái | Position target, rad |
| `base_hubfr_joint` | Góc lái trước phải | Position target, rad |
| `base_wheelrl_joint` | Quay bánh sau trái | Velocity target, rad/s |
| `base_wheelrr_joint` | Quay bánh sau phải | Velocity target, rad/s |
| `hubfl_wheelfl_joint` | Quay bánh trước trái | Passive nếu không được dẫn động |
| `hubfr_wheelfr_joint` | Quay bánh trước phải | Passive nếu không được dẫn động |
| `body_lidar_joint` | Liên kết LiDAR với robot | Không đưa vào action |

Hai steering joint có `physics:lowerLimit = -45`, `physics:upperLimit = 45` (độ đối với angular limit USD), initial angular position/velocity bằng 0. Trong Isaac Lab dùng radian: ±π/4. Phải kiểm tra giới hạn sau khi compose asset; giới hạn thực tế có thể chặt hơn.

### 2.2. Việc Codex cần kiểm tra trước khi code

File USDA được cung cấp không chứa đầy đủ payload vật lý, vì vậy **không suy đoán** các thông số dưới đây từ tên joint hoặc hình minh họa:

| Thông số | Trạng thái |
|---|---|
| Wheelbase `L` | TBD: khoảng cách hai trục bánh (m) |
| Front track `Wf` | TBD: khoảng cách tâm bánh trước (m) |
| Rear track `Wr` | TBD: khoảng cách tâm bánh sau (m) |
| Wheel radius `r` | TBD: bán kính lăn hiệu dụng (m) |
| Chiều dương từng joint | TBD: thử nghiệm +/− từng joint |
| Hướng forward thực của xe | TBD: kiểm tra frame và mesh |
| Vị trí/góc lắp LiDAR, IMU | TBD: lấy từ composed USD hoặc đo xe thật |
| Loại/axis của `body_lidar_joint` | TBD: kiểm tra payload; không giả định là fixed hoặc revolute |
| Articulation root, joint names runtime | TBD: kiểm tra khi load USD |
| Mass, inertia, friction, effort/velocity limits | TBD: đọc payload và hiệu chỉnh |
| Hệ truyền động thực, mapping servo | TBD: kiểm tra đúng phiên bản xe |

Tìm các file payload trong repo, xác nhận chúng resolve khi spawn robot. Nếu thiếu, báo rõ file/parameter thiếu và không tự gán thông số như thể đã đo. Không ghi đè USD gốc nếu không cần.

### 2.3. Hệ tọa độ và spawn

Quy ước chuẩn cho module điều khiển/cảm biến (phải xác nhận mapping với asset): +X hướng đầu xe, +Y bên trái, +Z hướng lên, yaw dương rẽ trái; đơn vị m, s, rad.

- Robot scene key: `robot`; spawn path dự kiến `{ENV_REGEX_NS}/Robot`.
- Link thân xe dự kiến `{ENV_REGEX_NS}/Robot/base`, chỉ dùng sau khi xác nhận runtime.
- LiDAR gắn vào frame thân xe hoặc link cảm biến cố định theo thân. Không gắn vào bộ phận quay vật lý rồi lại quay tia bằng code (tránh tính góc quay hai lần).
- IMU đặt theo frame lắp thật; chuyển dữ liệu về body frame khi cần.
- Tắt sensor/render pipeline cũ trùng chức năng nếu asset có RTX LiDAR hoặc camera tự hoạt động. Không tắt variant Sensor một cách mù quáng nếu cần giữ transform/mount.
- Không cố định root xe; robot phải có thể di chuyển trên mặt phẳng và va chạm đúng vật cản.
- Chọn initial state hợp lệ, các bánh không xuyên sàn; reset velocity và steering targets nhất quán.

### 2.4. Actuator configuration

Dùng `ArticulationCfg` và `ImplicitActuatorCfg` theo API của phiên bản Isaac Lab đang cài.

| Group | Joint | Stiffness | Damping | Mục tiêu |
|---|---|---|---|---|
| rear_drive | 2 bánh sau | 0 | > 0 | Bám velocity target |
| front_steering | 2 steering joint | > 0 | > 0 | Bám position target |
| front_free | 2 joint quay bánh trước | 0 | 0 cho drive | Quay tự do nếu asset/phần cứng đúng cấu hình này |

Không đặt gain, effort limit, velocity limit theo số tùy ý rồi gọi là thông số thật. Kiểm tra USD drive hiện có, tránh actuator/drive chồng nhau; giữ friction vật lý phù hợp. Với front wheel passive, không gửi velocity target bắt bánh phải dừng; kiểm tra cơ cấu truyền động thực trước khi chốt.

## 3. Custom Rotating LiDAR

### 3.1. Đặc tả

Không dùng Depth Camera, không bắt buộc RTX/PhysX LiDAR trong training chính. Tận dụng Warp raycast và cơ sở sensor của Isaac Lab, ưu tiên MultiMeshRayCaster nếu version đang dùng hỗ trợ và thích hợp. Tự xây dựng lịch quét tuần tự và bộ đệm. Không giả định có sẵn class `RotatingLidarCfg` của NVIDIA; đây là API custom cần tạo.

| Parameter | Giá trị khởi đầu | Trạng thái |
|---|---:|---|
| `horizontal_fov_deg` | 360 | Đã chốt |
| `horizontal_resolution_deg` | 2 | Đã chốt |
| `num_rays` | 180 | Đã chốt |
| `vertical_channels` | 1 | Đã chốt |
| `vertical_angle_deg` | 0 | Mặt phẳng quét local |
| `rotation_frequency_hz` | 10 | Thử nghiệm, đo lại xe thật |
| `min_range_m` | 0.15 | Thử nghiệm |
| `max_range_m` | 12.0 | Thử nghiệm |
| `physics_dt` | 0.01 s | Thử nghiệm |
| `distance_noise_std_m` | 0.0 khi test; 0.01 khi randomization | Thử nghiệm |
| `dropout_probability` | 0.0 khi test; 0.02 khi randomization | Thử nghiệm |
| `latency_s` | 0 khi test; có thể thử 0–0.03 | Thử nghiệm |
| `scan_direction` | +1 hoặc −1 | TBD theo LiDAR thật |
| `mount_pos`, `mount_quat` | TBD | Đọc asset/đo thật |
| `yaw_offset` | TBD | Hiệu chuẩn LiDAR-body |

180 điểm là độ phân giải đầu ra người dùng chọn. Không mặc định đó là số phát laser vật lý mỗi vòng; driver thật có thể nội suy/resample. Cần đối chiếu dữ liệu `angles`, `distances`, quy ước góc, thứ tự và tần số scan thực tế.

### 3.2. Ray pattern và quy ước góc

Vector đầu ra được chuẩn hóa theo hướng thân xe sau khi hiệu chuẩn:

```python
angles = torch.arange(180, device=device, dtype=torch.float32) * (2.0 * torch.pi / 180.0)
# Công thức trên phải là 2 độ = pi/90 rad; 180 bins trải hết 2*pi.
directions = torch.stack((angles.cos(), angles.sin(), torch.zeros_like(angles)), dim=-1)
# (180, 3), không thêm điểm 360° trùng 0°.
```

| Index | Góc | Hướng body frame |
|---:|---:|---|
| 0 | 0° | Trước |
| 45 | 90° | Trái |
| 90 | 180° | Sau |
| 135 | 270° | Phải |
| 179 | 358° | Gần hướng trước |

Lịch thu nhận có thể quay thuận hoặc ngược, nhưng output phải giữ thứ tự bin chuẩn. Dùng pose cảm biến thực tại từng step để biến đổi ray origin/direction sang world frame. Hiệu chuẩn rotation giữa sensor và body; nếu yaw offset không trùng bội số 2°, xử lý bằng mapping/interpolation phù hợp. IMU không thay thế hiệu chuẩn ngoại tại LiDAR-body.

### 3.3. Quét tuần tự theo Physics Step

Với 10 vòng/s và 100 physics step/s:

- Thời gian một vòng: 0.1 s.
- Số điểm một vòng: 180.
- Số tia mỗi step: 18.
- Thời gian lý tưởng giữa hai tia: 0.1/180 ≈ 0.556 ms.

| Step | Index (quay theo chiều dương, bắt đầu tại 0) | Góc |
|---:|---|---|
| 1 | 0–17 | 0°–34° |
| 2 | 18–35 | 36°–70° |
| … | … | … |
| 10 | 162–179 | 324°–358° |

```text
Physics step -> lấy pose tại thời điểm đo
             -> xác định các bin đến hạn
             -> raycast GPU chỉ nhóm tia cần đo
             -> xử lý range/noise/dropout
             -> ghi scan buffer + timestamp + mask
             -> hoàn tất 180 bin: publish completed scan
             -> Actor đọc scan hoàn tất gần nhất
```

- Giai đoạn đầu có thể dùng full 180-ray pattern để kiểm tra hình học. Tuy nhiên bản rotating tối ưu **chỉ raycast 18 tia mỗi physics step** ở cấu hình trên, không tính toàn bộ 180 rồi slice. Tại 3000 env, khác biệt là 5.4 triệu so với 54 triệu lượt raycast mỗi giây mô phỏng.
- Dùng phase accumulator nếu `rotation_frequency * num_rays * physics_dt` không nguyên. Có xử lý wrap và publish đúng khi vượt cuối vòng. Không hardcode luôn 18 tia.
- Quét ở từng physics substep, không chỉ ở policy step; tránh lazy update của sensor khiến cả 10 nhóm tia dùng cùng một pose. Kiểm tra vòng lặp physics/scene update của phiên bản đang dùng và hook phù hợp; không thay đổi behavior của env chung nếu không cần.
- Quét theo nhóm 18 tia với một pose/step là xấp xỉ motion distortion, không phải từng tia vật lý theo thời gian liên tục. Nếu cần fidelity cao hơn, giảm `physics_dt` hoặc bổ sung nội suy pose có kiểm chứng.
- Dữ liệu một vòng là phép đo theo các tư thế xe khác nhau; giữ timestamp từng điểm, không giả định toàn bộ là snapshot cùng thời điểm.

### 3.4. API và dữ liệu đầu ra dự kiến

```python
# API custom mong muốn; chưa phải API đã tồn tại trong Isaac Lab.
lidar = RotatingLidarCfg(
    prim_path="{ENV_REGEX_NS}/Robot/base",  # verify composed path
    horizontal_fov_deg=360.0,
    horizontal_resolution_deg=2.0,
    rotation_frequency_hz=10.0,
    min_range_m=0.15,
    max_range_m=12.0,
    distance_noise_std_m=0.0,
    dropout_probability=0.0,
    debug_vis=False,
)
```

| Field | Shape | Ý nghĩa |
|---|---|---|
| `distances` | `[N,180]` | Completed scan, đơn vị m |
| `angles` | `[180]` hoặc `[N,180]` | Góc bin chuẩn, rad |
| `ray_hits_w` | `[N,180,3]` | Hit position tại thời điểm đo nếu cần debug |
| `timestamps` | `[N,180]` | Thời điểm đo từng bin |
| `valid_mask` | `[N,180]` | Điểm đo hợp lệ |
| `scan_ready` | `[N]` | Đã có ít nhất một completed scan sau reset |
| `scan_sequence` | `[N]` | Bộ đếm scan đã publish |
| `scan_timestamp` | `[N]` | Thời điểm hoàn tất scan |

Dùng GPU Tensor, tránh loop Python qua từng environment, tránh `.cpu()`, `.numpy()`, `.item()` mỗi physics step trong hot path. Debug visualization chỉ dùng với ít env.

Bộ đệm đang ghi và completed scan phải tách nhau. Phân biệt bin đã quét (`filled_mask`) với phép đo hợp lệ (`valid_mask`); mất tia không được ngăn publish cả vòng. Khi reset một env, xóa dữ liệu và mask của riêng env đó, không ảnh hưởng các env khác. Với phase chung, bỏ qua phần scan chưa đủ sau reset; hoặc dùng phase riêng theo env. Không publish dữ liệu lẫn trước/sau reset.

Quy ước no-hit/invalid: chọn một cách xử lý nhất quán với driver thật. Khởi đầu có thể map no-hit thành max range, giữ mask riêng; dropout/too-close cần xử lý riêng để không hiểu sai vật cản rất gần thành vùng trống. Không để NaN/Inf đi vào policy. Có thể normalize khoảng cách về [0,1] bằng chia max range. Khi chưa có completed scan, cần warm-up một vòng hoặc cung cấp trạng thái invalid rõ ràng; không coi toàn bộ max range là quan sát an toàn.

### 3.5. Mesh và các environment

- LiDAR phải phát hiện cả ba tường. Kiểm tra version của RayCaster/MultiMeshRayCaster, cách khai báo target, hỗ trợ static/dynamic mesh, và cách xử lý transforms.
- Nếu dùng single-mesh RayCaster, cần mesh tĩnh hợp nhất hoặc phương án phù hợp với implementation; nếu dùng MultiMeshRayCaster/custom Warp, kiểm tra mapping target theo env.
- Không mặc định mesh/collider PhysX nào cũng được Warp RayCaster nhìn thấy. Kiểm tra raycast targets thực sự được load.
- Loại trừ chính robot nếu không muốn self-hit; giữ đúng vùng bị che khuất nếu cần mô phỏng sát phần cứng.
- Mỗi env chỉ được nhận vật cản của chính nó (hoặc world geometry chủ ý dùng chung). Tránh tia đi xuyên sang môi trường clone bên cạnh khi max range lớn hơn env spacing.
- Nếu vách tường thay đổi theo curriculum/randomization, phải bảo đảm mesh/transform raycast cập nhật đúng, đồng nhất với collision mesh.

## 4. IMU và Encoder

### 4.1. IMU

Dùng `ImuCfg`/IMU sensor có sẵn trong phiên bản Isaac Lab hiện tại. Mount vào frame thân xe hoặc vị trí IMU thật. Tần số cập nhật khởi đầu 100 Hz, policy có thể đọc ở 10 Hz. Tần số/pose này cần đối chiếu phần cứng.

Dữ liệu cần trước mắt: gyro Z theo body frame (rad/s). Có thể tích phân gyro để tính yaw tương đối từ lúc bắt đầu episode; reset giá trị tham chiếu đúng lúc. Nếu firmware có orientation estimate đáng tin cậy, dùng cùng phương pháp estimate trong simulation.

**Lưu ý:** Gyroscope đo vận tốc góc, không tự cho yaw tuyệt đối; tích phân có drift. Quaternion ground truth của simulator không nên đưa trực tiếp vào Actor nếu không có tín hiệu tương đương trên phần cứng. IMU không cho biết hướng lối ra và không tự xác định góc lắp LiDAR.

### 4.2. Encoder

Giai đoạn đầu lấy `joint_vel` hai bánh sau (rad/s) từ articulation để mô phỏng encoder. Chuẩn hóa dấu theo chiều lăn tiến của từng bánh. Ước lượng vận tốc trung điểm trục sau:

```text
v_est = r * (wheel_speed_left + wheel_speed_right) / 2
```

Nếu xe thật chỉ có encoder động cơ chung, cần mapping qua gear ratio hoặc hiệu chuẩn quan hệ counts/s → m/s; không giả định có 2 encoder độc lập. Đọc steering joint position nếu mô hình phần cứng có feedback tương đương; nếu không, dùng góc servo ước lượng/command history có mô phỏng độ trễ.

## 5. Custom Ackermann Action

### 5.1. Action contract đã chốt

**Không dùng Linear Velocity + Angular Velocity và không xuất 4 joint action độc lập.**

```text
Actor output: [a_v, a_delta], mỗi giá trị trong [-1,1] sau clamp
Physical command: [v_ref (m/s), delta_ref (rad)]
v_ref     = a_v     * max_velocity
delta_ref = a_delta * max_steering
```

| Tham số | Giá trị thử nghiệm |
|---|---:|
| `action_dim` | 2 |
| `max_velocity` | 0.5 m/s (tiến/lùi đối xứng) |
| `max_steering` | 30° = π/6 rad (virtual steering angle) |
| `wheelbase`, `front_track_width`, `rear_track_width`, `wheel_radius` | TBD |
| `steering_rate_limit`, `wheel_speed_limit`, `accel_limit` | TBD; lấy theo xe thật khi có |

`delta_ref` là góc bánh trước tương đương của bicycle model, không phải góc quay trục servo RC. Với xe thật cần mapping virtual steering → servo dựa trên cơ cấu/calibration. Không mặc định hai bánh trước có cùng góc.

### 5.2. Công thức động học

Giả định `v` là vận tốc tại trung điểm trục sau, +X tiến, yaw/steering dương sang trái, không trượt ngang. Các biểu thức không chia cho `v`, do đó cho phép `v=0` nhưng vẫn đánh lái.

```text
kappa   = tan(delta) / L
omega_z = v * kappa

delta_FL = atan2(L * kappa, 1 - Wf * kappa / 2)
delta_FR = atan2(L * kappa, 1 + Wf * kappa / 2)

omega_RL = (v - omega_z * Wr / 2) / r
omega_RR = (v + omega_z * Wr / 2) / r
```

`omega_z` là vận tốc góc thân xe dự kiến, không phải action thứ hai. `omega_RL/RR` là vận tốc góc bánh sau.

Giới hạn `kappa` sao cho hai mẫu số steering dương, cả hai góc bánh nằm trong giới hạn vật lý/USD và tốc độ bánh không vượt actuator limit. Với steering limit đối xứng `alpha < π/2`, một giới hạn hình học bảo thủ là:

```text
kappa_max = tan(alpha) / (L + Wf * tan(alpha) / 2)
kappa = clamp(kappa, -kappa_max, +kappa_max)
```

Sau khi clamp curvature phải tính lại mọi target từ cùng curvature. Nếu giới hạn steering hai bên không đối xứng, dùng bound theo từng chiều. Nếu wheel speed limit bị vượt, giảm v đồng bộ để giữ curvature thay vì clip từng bánh độc lập. Áp dụng joint sign/zero offset đúng theo asset; kiểm tra limit trong hệ joint thực.

### 5.3. Triển khai ActionTerm

Tạo `AckermannAction` và `AckermannActionCfg`, theo hợp đồng `ActionTerm` của Isaac Lab cài thực tế. Tìm joint ID theo tên và bảo đảm thứ tự FL/FR, RL/RR đúng, không phụ thuộc thứ tự regex trả về.

```python
# Pseudocode: cấu trúc cốt lõi, chưa phải class ActionTerm hoàn chỉnh.
def process_actions(self, actions):
    self._raw_actions[:] = actions
    a = actions.clamp(-1.0, 1.0)
    v = a[:, 0] * self.cfg.max_velocity
    delta = a[:, 1] * self.cfg.max_steering
    # Validate geometry; convert delta -> feasible curvature.
    kappa = torch.tan(delta) / self.cfg.wheelbase
    kappa = self.limit_curvature(kappa)
    v = self.limit_velocity(v, kappa)
    L = self.cfg.wheelbase
    Wf = self.cfg.front_track_width
    Wr = self.cfg.rear_track_width
    r = self.cfg.wheel_radius
    omega_z = v * kappa
    fl = torch.atan2(L * kappa, 1.0 - Wf * kappa / 2.0)
    fr = torch.atan2(L * kappa, 1.0 + Wf * kappa / 2.0)
    rl = (v - omega_z * Wr / 2.0) / r
    rr = (v + omega_z * Wr / 2.0) / r
    # Map physical convention to actual joint signs/zero offsets.
    self._steering_targets[:] = self.map_steering(fl, fr)
    self._wheel_targets[:] = self.map_wheel_velocity(rl, rr)
    # Store processed physical command after limiting.
    self._processed_actions[:] = torch.stack((v, torch.atan(L * kappa)), dim=-1)

def apply_actions(self):
    self._asset.set_joint_position_target(
        self._steering_targets, joint_ids=self._steering_joint_ids)
    self._asset.set_joint_velocity_target(
        self._wheel_targets, joint_ids=self._rear_wheel_joint_ids)
```

- `process_actions`: gọi theo policy step, tạo target theo batch `[N,2]`.
- `apply_actions`: áp dụng ở physics substep theo lifecycle ActionManager.
- Expose `action_dim`, `raw_actions`, `processed_actions`; dùng các property/kiểu dữ liệu đúng version. Khởi tạo buffers trên đúng device.
- Reset theo `env_ids`: raw/processed actions, target và state rate limiter (nếu có) về trạng thái hợp lệ. Không reset toàn batch nếu chỉ một env reset.
- Có thể bổ sung giới hạn tốc độ servo/độ trễ motor sau khi mapping động học hoạt động. Không đặt thêm 4 action điều khiển trực tiếp cho cùng joint.

### 5.4. API cấu hình mong muốn

```python
# Pseudocode: các tham số hình học bắt buộc phải được điền từ asset/xe thật.
@configclass
class ActionsCfg:
    ackermann = AckermannActionCfg(
        asset_name="robot",
        rear_wheel_joint_names=["base_wheelrl_joint", "base_wheelrr_joint"],
        steering_joint_names=["base_hubfl_joint", "base_hubfr_joint"],
        max_velocity=0.5,
        max_steering=math.pi / 6,
        wheelbase=L,
        front_track_width=Wf,
        rear_track_width=Wr,
        wheel_radius=r,
    )
```

### 5.5. Mapping simulation ↔ firmware

```text
                           PPO Actor
                               |
                  [v_ref (m/s), delta_ref (rad)]
                               |
             +-----------------+------------------+
             |                                    |
       Isaac Lab custom                      Firmware/driver
       Ackermann Action                      trên xe thật
             |                                    |
       +-----+-----+                        +-----+-----+
       |           |                        |           |
   RL/RR wheel   FL/FR steering          Speed PI/PID   Servo mapping
   velocity      joint position          -> motor        -> 1 servo
```

Firmware phải có cùng đơn vị, scaling, giới hạn và quy ước dấu. Nếu xe dùng một motor và cơ cấu vi sai, không yêu cầu firmware điều khiển độc lập từng bánh sau; các target riêng trong simulator là xấp xỉ động học phù hợp cần kiểm chứng. Phản hồi encoder để bám v; servo mapping từ `delta_ref` sang lệnh thật. Không coi throttle là m/s. Có watchdog, dừng an toàn và giới hạn vật lý trước khi thử policy trên xe thật.

## 6. Tích hợp observation và tần số (đề xuất, chưa khóa thiết kế)

| Observation | Dimension | Nguồn |
|---|---:|---|
| LiDAR completed scan | 180 | Custom LiDAR |
| Linear velocity | 1 | Encoder estimate |
| Angular velocity Z | 1 | IMU gyro |
| Relative yaw (sin, cos) | 2 | IMU/heading estimator |
| Steering angle | 1 | Feedback hoặc estimate tương đương thật |
| Previous action | 2 | Policy history |
| Tổng cơ sở | 187 | Nếu dùng đủ các trường trên |

Có thể thêm `valid_mask` (180D), `scan_age` (1D), `scan_ready` (1D) hoặc observation history nếu cần; khi đó thay đổi dimension theo đúng cấu hình. Chưa bắt buộc mạng CNN/MLP riêng cho LiDAR; MLP là baseline. Không cung cấp ground truth privileged vào Actor trừ khi có tín hiệu tương đương thật; có thể dùng ground truth cho critic/reward về sau.

```yaml
# Giá trị thử nghiệm, chỉnh sau benchmark
simulation:
  physics_dt: 0.01
  decimation: 10        # policy 10 Hz
  num_envs: 1          # debug trước, sau đó 16, 64, 256, 1024...
lidar:
  horizontal_fov_deg: 360
  horizontal_resolution_deg: 2
  num_rays: 180
  rotation_frequency_hz: 10
  min_range_m: 0.15
  max_range_m: 12.0
  distance_noise_std_m: 0.0
  dropout_probability: 0.0
  debug_vis: false
imu:
  enabled: true
  update_period: 0.01
encoder:
  enabled: true
action:
  type: AckermannAction
  dim: 2
  max_velocity_mps: 0.5
  max_virtual_steering_deg: 30
  wheelbase_m: null
  front_track_width_m: null
  rear_track_width_m: null
  wheel_radius_m: null
camera:
  enabled: false
```

## 7. Tổ chức code đề xuất

Không tạo lại toàn bộ project nếu repo hiện có structure khác. Tích hợp theo conventions của repo, giữ manager-based hoặc direct workflow hiện tại.

```text
<task_package>/
├── assets/
│   └── quanser_cfg.py
├── sensors/
│   └── rotating_lidar/
│       ├── __init__.py
│       ├── rotating_lidar.py
│       ├── rotating_lidar_cfg.py
│       ├── rotating_lidar_data.py
│       └── patterns.py
├── mdp/
│   ├── actions/
│   │   ├── __init__.py
│   │   ├── ackermann_action.py
│   │   └── ackermann_action_cfg.py
│   ├── observations.py
│   ├── rewards.py           # ngoài scope hiện tại
│   ├── terminations.py      # ngoài scope nhiệm vụ hiện tại
│   ├── events.py
│   └── curriculum.py        # ngoài scope hiện tại
├── <task>_env_cfg.py
└── tests/                  # hoặc scripts debug theo repo
    ├── test_robot_joints.py
    ├── test_ackermann_action.py
    └── test_rotating_lidar.py
```

## 8. Checklist kiểm tra và tiêu chí nghiệm thu

### Robot và actuator

- [ ] USD resolve đầy đủ payload, root articulation và joint IDs đúng.
- [ ] Log geometry thật/đo từ asset, axis và dấu từng joint; không dùng số giả định mà không ghi rõ.
- [ ] Xe tiến/lùi thẳng đúng chiều, hai bánh trước quay tự do nếu đúng cấu hình cơ khí.
- [ ] Steering hai bánh có chiều đúng, bánh trong cua có góc lớn hơn về độ lớn.
- [ ] Không vượt limits; khi v=0 vẫn đánh lái được nhưng không có lệnh thân xe quay tại chỗ.
- [ ] So sánh vận tốc/góc quay đo được với kinematic prediction ở tốc độ chậm; kiểm tra trượt, ma sát, gain.

### Action test (không cần train)

Các lệnh dưới đây là lệnh vật lý sau scaling, không phải action normalized:

| v (m/s) | delta | Hành vi mong muốn |
|---:|---:|---|
| +0.5 | 0° | Tiến thẳng |
| -0.5 | 0° | Lùi thẳng |
| +0.3 | +30° | Tiến, đánh lái trái |
| +0.3 | -30° | Tiến, đánh lái phải |
| -0.3 | +30° | Lùi, đánh lái trái; yaw rate âm |
| -0.3 | -30° | Lùi, đánh lái phải; yaw rate dương |
| 0 | ±30° | Đứng yên, đánh lái; wheel speed target bằng 0 |
| 0 | 0° | Dừng, bánh hướng thẳng |

Nếu virtual angle 30° không khả thi theo geometry, target thực phải giảm theo curvature limit. Kiểm tra symmetry, wheel ratio, limits, NaN và reset riêng env. Không coi test thành công nếu chỉ kiểm tra command mà không kiểm tra chuyển động thật của simulator.

### LiDAR test

- [ ] Xe đứng yên, đặt tường trước/trái/sau/phải ở khoảng cách đã biết; verify index 0/45/90/135 và khoảng cách đo.
- [ ] Đủ đúng 180 bin, không có điểm 360° trùng 0°; kiểm tra hướng khi robot yaw 90°/180°.
- [ ] Với 10 Hz, dt=0.01: publish scan đủ sau 10 step, thứ tự acquisition đúng; timestamps tăng theo thứ tự acquisition.
- [ ] Kiểm tra frequency không chia hết cho physics rate; không bỏ tia hoặc publish scan thiếu.
- [ ] Khi xe di chuyển, pose ở các nhóm tia khác nhau; kiểm tra motion distortion có thực.
- [ ] Test no-hit, min range, dropout, noise; không NaN/Inf trong observation; scan vẫn publish khi có dropout.
- [ ] Reset một env giữa vòng quét: không trộn dữ liệu cũ, các env khác vẫn hoạt động bình thường.
- [ ] Tất cả tường của env hiện tại được phát hiện; không có cross-env hit.
- [ ] Đếm số tia thực sự raycast; bản optimized không raycast 180 tia rồi bỏ 162.

### IMU, Encoder và tích hợp

- [ ] Xe đứng yên: gyro và velocity gần 0 khi chưa thêm noise.
- [ ] Xe tiến/lùi: encoder velocity đúng dấu; IMU gyro Z phù hợp chiều quay thân.
- [ ] Test yaw estimate từ gyro; không nhầm yaw tuyệt đối với yaw tương đối.
- [ ] Actor nhận đúng shape, dtype, device và normalization; có cơ chế warm-up/invalid scan.
- [ ] Test headless, debug visualization chỉ bật khi cần.
- [ ] Benchmark số env 1 → 16 → 64 → 256 → 1024 hoặc cao hơn theo VRAM; log physics/policy steps/s, sensor time, GPU/CPU memory và utilization. Không khẳng định Custom nhanh hơn PhysX nếu chưa đo.

## 9. Yêu cầu thực thi dành cho Codex

1. Kiểm tra repo hiện tại, version Isaac Sim/Isaac Lab, APIs của `ArticulationCfg`, `ActionTerm`, `ImuCfg`, Warp raycast và RayCaster/MultiMeshRayCaster. Dùng API đúng version, không copy tên class/tham số từ phiên bản khác mà chưa xác minh.
2. Mở composed USD và các payload, xác nhận geometry, joint types/axes, link path, actuator và mount. Báo cáo các thông số chưa xác định; giữ chúng thành config bắt buộc, không âm thầm gán giá trị thực tế.
3. Tích hợp robot config và Ackermann Action, chạy test tiến/lùi/đánh lái độc lập với RL.
4. Xây dựng LiDAR 180 tia kiểm tra hướng, sau đó thực hiện quét tuần tự GPU và completed scan buffer. Ưu tiên tận dụng implementation có sẵn khi phù hợp; nếu API không hỗ trợ đúng nhóm tia, giải thích phương án custom Warp thay thế.
5. Tích hợp IMU và encoder, expose observation functions; test multi-env reset, timing và performance.
6. Chạy các smoke test/unit test có thể thực hiện trong môi trường hiện tại. Báo cáo file thay đổi, lệnh chạy, kết quả thực tế, lỗi/blocker và những mục chưa test. Không tuyên bố đã chạy simulator hoặc train nếu chỉ kiểm tra tĩnh.
7. Chưa mở rộng sang reward, curriculum, training PPO dài hạn hoặc thay đổi toàn bộ repo khi chưa hoàn thành các bước kiểm tra trên.

**Kết quả mong muốn:** Robot có thể nhận lệnh `[v_ref, delta_ref]`, mô phỏng chuyển động Ackermann đúng chiều và xuất scan LiDAR 180D theo thời gian thực mô phỏng, gyro và encoder ở dạng batch sẵn sàng cho RL. Toàn bộ các module phải có thể dùng lại khi chuyển sang firmware/driver thật với cùng giao diện điều khiển và preprocessing.
