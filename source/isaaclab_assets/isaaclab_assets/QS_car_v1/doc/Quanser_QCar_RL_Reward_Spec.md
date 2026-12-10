# Quanser QCar — Đặc tả Reward và Termination cho PPO

**Mục đích:** Tài liệu yêu cầu kỹ thuật để Codex triển khai và kiểm thử reward cho bài toán xe tự quay đầu trong không gian hẹp trên Isaac Sim + Isaac Lab.

**Tài liệu nền:** `Quanser_QCar_RL_Technical_Spec.md` (robot, cảm biến, action). Giữ nguyên các quyết định trong tài liệu đó. File này bổ sung Reward và Termination, không thay thế cấu hình robot.

**Trạng thái:** Thiết kế V1, chưa huấn luyện hoặc kiểm chứng thực nghiệm. Mọi trọng số, ngưỡng và kích thước chưa được xác nhận đều là giá trị thử nghiệm hoặc TBD. Code minh họa là đặc tả triển khai, không phải module đã chạy.

---

## 1. Bài toán và phạm vi

Xe Quanser có cơ cấu Ackermann, đi vào vùng có ba mặt bị chắn (trước, trái, phải), lối ra ban đầu nằm phía sau. PPO phải tự học tiến, lùi, dừng và đánh lái để đưa đầu xe về hướng lối ra, không va chạm và hoàn thành nhanh. Không lập trình sẵn chuỗi thao tác quay đầu.

```text
              Tường trước
        +---------------------+
        |         ^           |
        |       [QCar]        |
  Tường |                     | Tường
  trái  |                     | phải
        +                     +
                 Lối ra
                    v
```

V1: hoàn thành khi xe đã hướng đầu về lối ra và có hành lang đủ rộng để tiến ra; chưa bắt buộc toàn bộ xe phải chạy qua cửa ra. Không coi việc chỉ lùi ra ngoài là thành công. Đề xuất giữ xe trong vùng nhiệm vụ đến khi quay đầu xong; nếu muốn cho phép quay bên ngoài cửa ra thì cần định nghĩa lại task rõ ràng. Việc thực sự lái xe qua cửa ra là task mở rộng, không tự thêm ở V1.

| Thành phần | Thiết kế đã thống nhất |
|---|---|
| Thuật toán | PPO |
| LiDAR | Custom Rotating LiDAR, Warp GPU, quét tuần tự 360° |
| Số điểm / độ phân giải | 180 điểm/vòng, 2°/điểm |
| Robot state | IMU, Encoder, steering feedback/estimate |
| Action | Custom Ackermann `[linear_velocity, steering_angle]` (2D) |
| Camera | Không sử dụng |
| Physics / policy | 100 Hz / 10 Hz (đề xuất) |
| LiDAR frequency | 10 Hz (thử nghiệm, đối chiếu driver thật) |
| Mục tiêu | Quay đầu an toàn, nhanh, chuẩn bị Sim-to-Real |

Ba ý tưởng reward gốc của người dùng:

1. Khoảng cách các tia LiDAR phía trước từ -20° đến +20° càng lớn càng tốt.
2. Tính ngưỡng an toàn riêng theo từng tia và hình học xe; càng nhiều tia vi phạm, càng gần thân xe thì phạt càng nặng.
3. Thời gian hoàn thành nhiệm vụ càng ngắn càng tốt.

Bổ sung đã thống nhất: phạt va chạm vật lý và thưởng hoàn thành nhiệm vụ. V1 chỉ có 5 term; chưa phạt đổi chiều tiến/lùi, action rate, steering angle, quãng đường hoặc tự thêm reward khác.

## 2. Dữ liệu đầu vào và quy ước

### 2.1. LiDAR

Đọc completed scan từ module Custom Rotating LiDAR hiện có. Không viết lại cảm biến ở bước này.

| Field | Shape | Đơn vị / ý nghĩa |
|---|---|---|
| `distances` | `[N, 180]` | m, khoảng cách chưa normalize |
| `angles` | `[180]` hoặc `[N,180]` | rad, góc bin đã hiệu chuẩn về thân xe hoặc có transform rõ ràng |
| `valid_mask` | `[N,180]` | Trạng thái phép đo hợp lệ |
| `scan_ready` | `[N]` | Có completed scan sau reset |
| `scan_sequence` | `[N]` | ID scan dùng để phát hiện scan mới |
| `timestamps` | `[N,180]` | Thời điểm đo từng bin |
| `scan_timestamp` | `[N]` | Thời điểm publish completed scan |

Quy ước thân xe: +X hướng đầu xe, +Y bên trái, +Z hướng lên; yaw dương rẽ trái. Kiểm tra transform thực của asset và chiều quay LiDAR. IMU hỗ trợ đo yaw rate/ước lượng heading, không tự hiệu chuẩn góc lắp LiDAR.

Nếu scan có thứ tự 0°, 2°, ..., 358° theo body frame, vùng trước gồm index `[170..179, 0..10]`, tổng cộng 21 điểm. Không hardcode nếu thứ tự/góc thực khác. Dùng mask theo góc đã wrap về [-π,π].

```python
angles_wrapped = torch.atan2(torch.sin(angles), torch.cos(angles))
front_mask = angles_wrapped.abs() <= math.radians(20.0) + 1e-6
```

Các reward về khoảng cách dùng mét, không dùng trực tiếp LiDAR observation đã normalize.

### 2.2. Validity và scan tuần tự

- Phân biệt no-hit hợp lệ (không có vật cản trong tầm đo, có thể biểu diễn bằng max range), dropout/invalid (không biết), và too-close (không an toàn; không map thành max range).
- Nếu interface hiện tại không phân biệt được ba trạng thái trên, bổ sung metadata/status hoặc adapter nhỏ, không suy ra chỉ từ giá trị max range.
- Không thưởng vì tia bị mất, không xem scan chưa sẵn sàng như vùng trống; không để NaN/Inf đi vào reward.
- Đề xuất V1 debug với noise/dropout bằng 0, sau đó mới thử nhiễu. Khi có invalid: front score chỉ tính từ scan đủ tin cậy; lựa chọn bảo thủ ban đầu là yêu cầu đủ 21 bin front hợp lệ. Scan không đủ thì không thưởng progress và không báo success; ghi log coverage.
- Safety penalty chỉ dùng các phép đo biết được khoảng cách hoặc trạng thái too-close; invalid thông thường không chứng minh an toàn. ContactSensor vẫn hoạt động. Khi chuyển sang phần cứng, cần cơ chế dừng an toàn nếu scan quá cũ hoặc thiếu dữ liệu quan trọng.
- Khi reset env: xóa baseline, sequence và trạng thái task của riêng env đó. Không lấy scan cũ từ episode trước. Nên giữ xe đứng yên đến khi có scan đầu tiên, hoặc có cơ chế warm-up rõ ràng và kiểm thử.
- Vì LiDAR quay tuần tự, các tia có timestamp khác nhau. V1 dùng completed scan ở tốc độ thấp; không giả định đây là snapshot chính xác tại pose hiện tại. Nếu cần, deskew bằng pose/odometry trong bước sau. Ngưỡng success và safety cần được kiểm tra với scan age thực.

## 3. Reward 1 — Front Clearance Progress

### 3.1. Front clearance score

Gọi F là tập 21 tia trong khoảng [-20°, +20°]. Giá trị d_i là khoảng cách đo hợp lệ, được clamp theo [0, D_max]. D_max là max range đã cấu hình cho LiDAR (12 m là giá trị thử nghiệm ở tài liệu nền, chưa xác nhận trên xe thật).

$$
D_{mean}=\frac{1}{21}\sum_{i\in F}d_i,\qquad D_{min}=\min_{i\in F}d_i
$$

$$
\Phi_t=0.7\frac{D_{mean}}{D_{max}}+0.3\frac{D_{min}}{D_{max}}
$$

Phi thuộc [0,1]. Mean khuyến khích đầu xe hướng vùng rộng; min tránh việc một số ít tia xa che giấu chướng ngại phía trước. Giữ tỷ lệ 0.7/0.3 ở baseline, expose config để tuning.

### 3.2. Thưởng theo tiến triển, không thưởng đứng yên

$$
r_{progress,t}=\Phi_t-\Phi_{previous}
$$

- Giá trị dương khi vùng trống trước tăng, âm khi giảm, bằng 0 khi không đổi. Không clamp phần âm về 0 (có thể gây khai thác reward bằng dao động).
- Chỉ cập nhật khi publish scan mới, không trả lại cùng một progress ở mọi policy step.
- Scan hợp lệ đầu tiên sau reset chỉ khởi tạo baseline, không thưởng. Sau khoảng scan invalid/stale, tái khởi tạo baseline khi có dữ liệu hợp lệ, tránh thưởng do lỗi dữ liệu.
- Không phạt riêng việc lùi hoặc tạm giảm front clearance; thao tác quay đầu nhiều điểm có thể cần lùi/tiến. Progress là shaping term, không phải điều kiện thành công.
- Với gamma < 1, chênh lệch đơn giản không phải potential-based shaping bảo toàn policy một cách tổng quát. V1 dùng đúng ý tưởng trên; nếu quan sát reward hacking, đánh giá riêng biến thể `gamma*Phi_next - Phi_prev` với terminal handling phù hợp. Không đổi baseline mà không báo cáo.
- Nếu D_max lớn làm tín hiệu shaping quá nhỏ trong phòng hẹp, cân nhắc một `front_reward_clip_distance_m` riêng ở lần tuning sau (không thay max range sensor).

## 4. Reward 2 — Safety Zone Penalty theo từng tia

### 4.1. Tính footprint xe thực, không dùng một ngưỡng tròn chung

Codex cần đo collision geometry sau compose USD, kể cả bánh xe/cản xe và góc đánh lái có thể làm footprint rộng hơn. Không dùng wheelbase thay cho chiều dài tổng thể, không tự giả định LiDAR đặt giữa xe.

TBD: chiều dài thân `L_body`, chiều rộng `W_body`, tọa độ mount LiDAR, yaw offset, kích thước bao cả bánh, ngưỡng an toàn tối thiểu. Dùng footprint chữ nhật bảo thủ bao toàn bộ xe ở các góc lái hợp lệ cho V1; có thể cải tiến thành polygon/footprint phụ thuộc steering sau.

Nếu LiDAR ở giữa footprint chữ nhật:

$$
d_{body,i}=\min\left(\frac{L_{body}/2}{|\cos\theta_i|},\frac{W_{body}/2}{|\sin\theta_i|}\right)
$$

Nếu LiDAR lệch tâm (trường hợp tổng quát): cho footprint `[x_min,x_max] × [y_min,y_max]` và mount `(x_s,y_s)` nằm trong footprint. Hướng tia trong body frame là `(u_x,u_y)`.

```text
t_x = (x_max - x_s)/u_x   nếu u_x > eps
    = (x_min - x_s)/u_x   nếu u_x < -eps
    = +inf               nếu |u_x| <= eps

t_y = (y_max - y_s)/u_y   nếu u_y > eps
    = (y_min - y_s)/u_y   nếu u_y < -eps
    = +inf               nếu |u_y| <= eps

d_body = min(t_x, t_y)
```

Xác nhận origin nằm trong footprint; nếu không, dùng ray-polygon intersection hoặc sửa mount/footprint phù hợp, không áp công thức trên một cách mù quáng. Tính vector hóa, precompute 180 ngưỡng khi geometry và calibration cố định. Nếu randomize kích thước/mount, cập nhật đúng theo env.

$$
d_{safe,i}=k_s d_{body,i}
$$

Baseline `k_s = 1.1` (biên tăng 10% theo khoảng cách tia từ LiDAR). Đây là biên theo tia, không tương đương khoảng đệm vật lý đều theo mọi cạnh. Có thể mở rộng rectangle theo khoảng đệm mét nếu cần; V1 giữ hệ số đã thống nhất. Không chọn vùng an toàn quá lớn khiến thao tác quay đầu khả thi trở thành bất khả thi.

### 4.2. Mức vi phạm và penalty

$$
e_i=\max\left(0,\frac{d_{safe,i}-d_i}{d_{safe,i}}\right)
$$

$$
r_{safety}=-\frac{1}{180}\sum_{i=0}^{179}e_i^2
$$

Chọn mean trên **180 bin cố định** thay vì sum để dễ so sánh các độ phân giải; không chia theo số tia vi phạm. Với cùng một bộ giá trị, thêm tia vi phạm hoặc tăng mức vi phạm sẽ làm penalty nặng hơn. Bình phương có độ dốc lớn hơn khi xâm nhập sâu nhưng với e trong [0,1], e² nhỏ hơn e; cần tuning weight theo scale thực tế.

```python
# Pseudocode tensor [N, 180], khoảng cách đã được xử lý status.
safe = safe_distance.clamp_min(1e-6)
error = ((safe - distances_m) / safe).clamp(0.0, 1.0)
error = torch.where(known_measurement, error, torch.zeros_like(error))
penalty = -error.square().mean(dim=-1)
```

Ví dụ một tia có d_safe = 0.3 m:

| d_i | e_i | e_i² |
|---:|---:|---:|
| 0.40 | 0 | 0 |
| 0.30 | 0 | 0 |
| 0.24 | 0.2 | 0.04 |
| 0.15 | 0.5 | 0.25 |

Safety penalty là tín hiệu tránh gần vật cản, **không phải phép xác định va chạm vật lý**. Tia 2D có thể bỏ sót vật cản giữa hai bin hoặc ngoài mặt phẳng quét; số tia cũng không phải số lần va chạm. V1 cần thêm ContactSensor.

## 5. Reward 3 — Time Penalty

Ý tưởng: mỗi giây chưa hoàn thành task bị phạt một lượng cố định. Không thưởng việc chỉ kết thúc episode sớm bằng cách đâm tường.

$$
R_{time,t}=-w_{time}\Delta t_{policy}
$$

Baseline `w_time = 0.5` mỗi giây; policy step_dt = 0.1 s -> -0.05 mỗi step; 10 s -> -5 (chưa discount).

Với Isaac Lab RewardManager có nhân `dt`, hàm term trả `-1.0` cho mỗi env đang ở step của episode; weight = 0.5. **Không trả `-dt` rồi để RewardManager nhân dt thêm lần nữa.** Xác định rõ thời gian warm-up có tính vào episode hay không; đề xuất đo thời gian task từ lúc cho policy điều khiển.

## 6. Reward 4 — Collision Penalty và ContactSensor

- Bật contact reporting cho các link có collider cần thiết; dùng `ContactSensor` hoặc API contact phù hợp với phiên bản Isaac Lab trong repo.
- Xét va chạm với ba tường và các vật cản khác, gồm thân xe/cản/bánh/hub nếu có thể chạm tường. Không coi lực tiếp xúc bánh với sàn hoặc self-contact hợp lệ là va chạm task.
- Kiểm tra API filter/shape của contact sensor: nếu filter nhiều body không được hỗ trợ theo cách mong muốn, chia nhóm sensor hoặc chọn cách lấy contact pair đúng phiên bản. Không dùng tổng lực mọi contact rồi phạt cả ground.
- Latch sự kiện va chạm trong mọi physics substep giữa hai lần policy update, hoặc dùng history đủ dài và kiểm chứng không bỏ sót contact ngắn. Reset latch theo từng env.
- Ngưỡng lực, thời gian xác nhận contact và filter path là TBD: kiểm tra test chạm nhẹ/chạm mạnh/tì tường; không đặt ngưỡng cao khiến va chạm nhẹ bị bỏ qua.
- `collision_event` là bool [N]. V1 terminate ngay khi có va chạm thật được xác nhận, nhận penalty một lần ở terminal step.

$$
R_{collision,t}=-100\;\mathbb{1}_{collision}
$$

Không đồng nhất safety intrusion và physical collision. Không dùng ContactSensor làm observation bắt buộc cho Actor; chỉ dùng trong reward, termination và đánh giá mô phỏng.

## 7. Reward 5 — Success Reward và định nghĩa hoàn thành

### 7.1. Heading mục tiêu

Với scene baseline luôn bắt đầu hướng thẳng vào ngõ cụt: yaw target có thể là initial yaw + π. Khi randomize initial pose, phải lấy hướng ra từ geometry/metadata của scene, không cộng π tùy tiện. Đề xuất mỗi env lưu `exit_center_w`, `exit_heading_w` (hướng dọc hành lang ra ngoài), và vùng task hoặc cửa ra.

$$
e_\psi=\operatorname{atan2}(\sin(\psi_{exit}-\psi),\cos(\psi_{exit}-\psi))
$$

IMU gyro đo yaw rate, yaw tương đối phải tích phân/estimate; không mặc định có heading tuyệt đối chính xác. Trong simulation, success có thể dùng ground-truth yaw và pose của xe. Actor không nhận ground truth nếu phần cứng không có tín hiệu tương đương.

### 7.2. Điều kiện Success V1

```python
success = (
    (heading_error.abs() < heading_tolerance_rad)
    & front_scan_reliable
    & (front_min_clearance_m > required_clearance_m)
    & exit_corridor_clear
    & in_task_region
    & (~collision_event)
)
```

| Điều kiện | Giá trị / yêu cầu |
|---|---|
| Heading tolerance | 15° (thử nghiệm) |
| Front clearance | TBD theo kích thước thân, lối ra, và tầm nhìn; dùng min trên front bins thay vì chỉ mean |
| Corridor clear | Kiểm tra xe thực sự hướng vào hành lang/cửa ra, đủ chỗ cho footprint tiến về phía lối ra; không chỉ dựa vào tia 0° |
| In task region | Vùng quay đầu được định nghĩa trong scene; không cho lùi hẳn ra ngoài rồi quay ở vùng rộng và nhận success trong bài toán V1 |
| Scan validity | Scan mới đủ tin cậy, không dùng scan trước reset hoặc scan quá cũ |
| Collision | Không xảy ra va chạm trong episode; collision có ưu tiên nếu trùng success |

`exit_corridor_clear` có thể triển khai bằng kiểm tra corridor hình học trong scene ba tường với footprint xe và vị trí cửa ra; ưu tiên phương án vector hóa đơn giản, không cần SLAM/planner đầy đủ. Tránh đánh dấu thành công khi xe quay đúng góc nhưng đang hướng vào tường bên hoặc không thể tiến ra. Nếu chưa có metadata lối ra, báo thiếu dữ liệu và thêm cấu hình scene rõ ràng, không thay bằng success chỉ dựa vào front score.

Đề xuất giữ success 1–2 completed scan liên tiếp nếu nhiễu làm flicker; V1 không noise có thể dùng 1 scan. Đây là tùy chọn thử nghiệm, không phải tiêu chí bắt buộc mới. Nếu dùng hold, latch/reset theo env và kiểm tra điều kiện vẫn đúng ở thời điểm terminal.

$$
R_{success,t}=100\;\mathbb{1}_{success}
$$

Success terminate ngay sau khi thỏa tiêu chí, thưởng đúng một lần. Không bắt buộc xe đứng yên ở cuối V1; nếu muốn yêu cầu dừng thì cần xác nhận mục tiêu riêng.

## 8. Reward tổng và quy ước dt trong Isaac Lab

Với ký hiệu trên, chọn tổng reward thực sự đưa cho PPO tại mỗi policy step:

$$
R_t = 10 r_{progress} + 5\Delta t\,r_{safety} - 0.5\Delta t -100\mathbb{1}_{collision} +100\mathbb{1}_{success}
$$

| Term | Weight khởi đầu | Hàm term trả về nếu RewardManager nhân dt |
|---|---:|---|
| `front_clearance_progress` | +10 | `delta_phi / step_dt` (0 nếu không có scan mới hợp lệ) |
| `safety_zone_penalty` | +5 | `-mean(e_i**2)` |
| `time_penalty` | +0.5 | `-1` |
| `collision_penalty` | -100 | `collision_event.float() / step_dt` |
| `success_reward` | +100 | `success_event.float() / step_dt` |

Các weight giữ theo trao đổi ban đầu. Quyết định bổ sung trong đặc tả: coi progress là phần thưởng theo sự kiện scan và terminal bonus/penalty là theo episode; chỉ safety/time là rate theo giây. Điều này tránh thay đổi ý nghĩa khi đổi policy dt. Nếu dùng DirectRLEnv hoặc custom manager không nhân dt thì áp dụng công thức R_t trực tiếp, không chia dt.

Ví dụ policy dt = 0.1 s, delta_phi = 0.03, safety = -0.04, không terminal: R = 0.3 - 0.02 - 0.05 = 0.23. Success bonus thực nhận +100, không phải +10; collision penalty thực nhận -100, không phải -10.

RewardManager chính thức có quy ước nhân weight với dt (xem tài liệu mục 13). Codex phải kiểm tra source của phiên bản được cài và log reward thực tế trước khi tuning. Trọng số này chưa tối ưu, terminal reward có thể quá lớn so với shaping; theo dõi contribution và điều chỉnh theo thực nghiệm, không tuyên bố đảm bảo hội tụ. Kiểm tra policy không học đứng yên, cố tình va chạm hoặc khai thác điểm invalid.

### Cấu hình mẫu (tên hàm custom, chưa phải API có sẵn)

```python
@configclass
class RewardsCfg:
    front_clearance_progress = RewTerm(
        func=mdp.front_clearance_progress, weight=10.0,
        params={"angle_range_deg": (-20.0, 20.0)},
    )
    safety_zone_penalty = RewTerm(
        func=mdp.lidar_safety_penalty, weight=5.0,
        params={"safety_factor": 1.1},
    )
    time_penalty = RewTerm(func=mdp.time_penalty, weight=0.5)
    collision_penalty = RewTerm(func=mdp.collision_event_reward, weight=-100.0)
    success_reward = RewTerm(func=mdp.success_event_reward, weight=100.0)
```

Tránh cập nhật state hai lần khi reward và termination cùng gọi một hàm. Tính và cache task signals một lần theo step ở vị trí phù hợp với lifecycle Isaac Lab, cả hai manager chỉ đọc cache. Kiểm tra thứ tự physics/substep -> sensor update -> task signals -> termination/reward -> reset; reward terminal phải được tính trên trạng thái trước reset.

## 9. Termination và Timeout

| Điều kiện | Loại kết thúc | Xử lý |
|---|---|---|
| Physical collision | Failure / terminated | Phạt collision một lần |
| Success | Success / terminated | Thưởng success một lần |
| Hết thời gian | Timeout / truncated | Không tự gán collision hoặc success |
| Ra ngoài vùng task theo cách không hợp lệ | Failure / terminated | Không thưởng success, log riêng; kiểm tra không tạo lối thoát reward bằng failure sớm |

Đề xuất max episode length 20 s để debug, cần điều chỉnh theo kích thước môi trường và tốc độ xe; không phải deadline đã thống nhất. Nếu dùng task boundary, chọn ranh giới không chặn các thao tác quay đầu hợp lệ. V1 không thêm term reward thứ sáu; nếu failure ngoài vùng tạo động cơ kết thúc sớm thì có thể giữ episode đến timeout trong trạng thái failure hoặc cân nhắc penalty riêng sau khi báo cáo, không silently thay đổi thiết kế.

Nếu nhiều điều kiện cùng xảy ra: collision > failure ngoài vùng > success > timeout. Xây dựng masks loại trừ nhau để log và terminal reward nhất quán, không vừa +100 vừa -100. Timeout đúng nghĩa truncated để PPO bootstrap theo runner; kiểm tra mapping của phiên bản runner đang dùng.

## 10. Tổ chức code và state

Tận dụng cấu trúc repo hiện có; tên file gợi ý, không ép tái cấu trúc:

```text
mdp/
  rewards.py          # năm reward term
  terminations.py     # success, collision, timeout, task boundary
  task_state.py       # shared cache/buffers, footprint thresholds, scan baseline
  events.py           # reset từng env nếu phù hợp lifecycle
  observations.py    # giữ observation hiện có
<task>_env_cfg.py    # RewardsCfg, TerminationsCfg, contact sensor, task params
```

Mỗi env lưu: `previous_phi`, `previous_phi_valid`, `last_scan_sequence`, `scan_age`, `collision_latch`, `success_event`, `failure_event`, `elapsed_task_time`, `exit_heading/region` và trạng thái reset cần thiết. Dùng Torch Tensor cùng device, shape [N] hoặc [N,180], không loop Python qua từng env hoặc chuyển CPU mỗi step. Reward trả shape [N], finite float. Termination trả [N] bool.

Không đưa reward/ground truth pose, contact force hoặc lối ra privileged vào Actor chỉ để tăng success. Observation nền là LiDAR + IMU + Encoder + steering + previous action; nếu cần thêm mask/scan age, ghi rõ dimension và đồng bộ với deployment. Có thể dùng privileged data cho reward/critic nếu repo đã hỗ trợ asymmetric actor-critic; chưa bắt buộc thay đổi kiến trúc policy.

## 11. Checklist kiểm thử trước khi train

| Test | Kết quả mong đợi |
|---|---|
| Front sector | Đúng 21 bin theo body frame, gồm -20°, 0°, +20°; kiểm tra khi xe xoay và khi sensor có offset |
| Front score | Tất cả tia 0 -> 0; tất cả D_max -> 1; d_i tăng hợp lệ -> score không giảm |
| Front progress | Scan đầu tiên -> 0; tăng clearance -> dương; giảm -> âm; đứng yên/scan lặp -> 0 |
| Invalid / stale | Dropout không làm tăng reward hoặc báo success giả; too-close không thành no-hit; không NaN/Inf |
| Footprint | Kiểm tra 0°,90°,180°,270° và góc chéo; LiDAR lệch tâm cho ngưỡng trước/sau khác nhau đúng geometry |
| Safety | Ngoài/đúng biên -> 0; thêm tia vi phạm hoặc xâm nhập sâu -> penalty nặng hơn; kiểm tra mean trên 180 |
| Contact ground | Xe đứng yên, bánh chạm sàn -> không collision |
| Contact wall | Thân hoặc bánh chạm tường -> collision; contact ngắn giữa policy steps không bị bỏ sót |
| Time | Hai episode cùng thời gian với dt khác nhau có time penalty tích lũy tương đương (chưa discount) |
| Success positive | Xe hướng ra, hành lang đủ chỗ, trong vùng task, scan hợp lệ và không collision -> success |
| Success negative | Lùi ra khi đầu vẫn hướng vào tường, quay đúng góc nhưng bị chặn, scan cũ/invalid, hoặc quay ngoài vùng -> không success |
| Terminal reward | +100 hoặc -100 đúng một lần; success đồng thời collision -> chỉ collision |
| Reset | Reset một env trong batch không làm đổi state hoặc scan baseline env khác |
| Vectorization | Chạy 1 env, sau đó 16/64/256 và tăng theo tài nguyên; kiểm tra shape, device, cross-env isolation |
| Rollout | Chạy policy ngẫu nhiên / scripted command chỉ để test, xác nhận reward/termination phản ánh hành vi; không hardcode chiến lược vào policy |

Log mỗi term (raw và weighted sau dt), success/collision/timeout/out-of-region rate, thời gian hoàn thành chỉ trên episode thành công, front score, min clearance, tỷ lệ bin vi phạm, mức độ vi phạm, scan coverage/age. Có thể log quãng đường và số lần chuyển tiến/lùi để đánh giá, **không đưa vào reward V1**. Dùng cùng tập scene và seed khi so sánh.

Sau khi test đạt: smoke test PPO ngắn nếu môi trường đã hoàn chỉnh và người dùng cho phép; chưa tuning dài hạn hoặc thêm curriculum trong scope này. Nếu không chạy được do thiếu Isaac Sim/GPU/payload/driver thì ghi rõ blocker, test nào chưa chạy; không giả lập kết quả pass.

## 12. Prompt dành cho Codex

> Đọc `Quanser_QCar_RL_Technical_Spec.md` và `Quanser_QCar_RL_Reward_Spec.md`, kiểm tra source code hiện tại và phiên bản Isaac Sim/Isaac Lab/PPO runner đang sử dụng. Giữ nguyên thiết kế robot, Custom Rotating LiDAR 180 điểm, IMU, Encoder và Custom Ackermann Action (Linear Velocity + Steering Angle).
>
> Triển khai 5 reward term: front clearance progress (-20° đến +20°, mean/min 0.7/0.3), safety penalty theo footprint và từng tia với hệ số an toàn 1.1, time penalty, physical collision penalty và success reward. Triển khai termination/timeout theo tiêu chí thực sự quay đầu về lối ra, không cho chỉ lùi ra ngoài hoặc quay đúng hướng nhưng bị chặn nhận success.
>
> Kiểm tra composed USD và scene để xác định kích thước footprint, vị trí/hướng lắp LiDAR, collision links, tường và metadata lối ra. Không tự giả định các thông số TBD là thông số phần cứng chính thức. Xử lý đúng scan sequence, valid mask, no-hit, dropout, scan age, contact history và reset riêng từng environment. Kiểm tra RewardManager nhân dt để terminal bonus/penalty đúng scale và không nhân thời gian hai lần.
>
> Ưu tiên code vector hóa GPU, tận dụng API đúng phiên bản, không tái cấu trúc repo không cần thiết và không thêm reward ngoài V1. Viết test/checklist, chạy kiểm tra đơn env rồi multi-env; báo cáo file đã sửa, thông số thực đã xác định, kết quả test, các blocker và giả định còn lại. Chưa cần train PPO dài hạn, curriculum hay tuning reward nếu chưa hoàn tất kiểm chứng.

## 13. Tài liệu tham khảo

- Đặc tả nền của dự án: `Quanser_QCar_RL_Technical_Spec.md`.
- NVIDIA Isaac Lab 2.3.0 — Managers (RewardManager, TerminationManager): https://isaac-sim.github.io/IsaacLab/v2.3.0/source/api/lab/isaaclab.managers.html
- NVIDIA Isaac Lab 2.3.0 — Environments (step lifecycle, step_dt): https://isaac-sim.github.io/IsaacLab/v2.3.0/source/api/lab/isaaclab.envs.html

Các link trên dùng để đối chiếu quy ước API; phiên bản repo thực tế chưa được xác nhận ở bước viết tài liệu này. Codex phải kiểm tra source local trước khi triển khai.
