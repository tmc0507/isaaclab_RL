# QCar Mixed

Task `Isaac-QCar-Mixed-v0` dùng checkpoint và TensorBoard dưới `logs/rsl_rl/qcar_mixed`. Task baseline `Isaac-QCar-V1` tiếp tục dùng config, observation và reward chữ U.

## Layout

Danh mục trong [layouts.py](../mixed/layouts.py) có 74 ID, gồm A01–A12, B01–B14, C01–C14, D01–D14, E01–E10 và F01–F10. Vật cản ghép từ đoạn tường có bề dày, hộp, trụ và các cụm chân bàn/ghế/kệ. Tường cong dùng đoạn thẳng ghép theo đường gấp khúc. Pool dùng kích thước nguyên thủy cố định, có độ phân giải từ danh mục tile.

Bank mặc định có tối đa bốn biến thể mỗi ID. Kiểm tra hình học chạy khi khởi tạo bank, bên ngoài rollout. Mỗi biến thể có pose bắt đầu, waypoint/pose bàn giao và một quỹ đạo mẫu Ackermann tích phân ở tâm trục sau. Đường mẫu kiểm tra cả hình bao chữ nhật của thân xe với obstacle quét theo trục phân cách. Bước lấy mẫu tối đa 25 mm và biên an toàn 26 mm che khoảng dịch chuyển của góc thân xe giữa mẫu trong cấu hình lái hiện tại. Các trụ có vỏ bao chữ nhật trong kiểm tra tĩnh, thiên về loại bỏ mẫu chật. Các chi tiết cao hơn giới hạn kiểm tra thân xe được loại khỏi phép kiểm tra XY. Bán kính mẫu khoảng 0,524 m.

- `Direct` có quỹ đạo mẫu đi tiến liên tục, kể cả khi phải rẽ.
- `Multi-point` có quỹ đạo mẫu đổi chiều, ví dụ A02 và B11.
- `Reposition` có đoạn lui hoặc chỉnh góc trước thao tác chính, ví dụ B10, B12, B14.
- `Infeasible` gồm C01, C03, C07, C13, C14 trong vùng thử đã giới hạn. C03 hẹp hơn envelope an toàn dù chiều rộng danh nghĩa gần thân xe.
- `Sensor-limited` gồm các biến thể gầm thấp E01/E02 và E03–E10. Những trường hợp có thông tin thiếu hoặc che khuất dùng để đánh giá. E01/E02 gầm đủ cao có thể vào bank train.

Quỹ đạo mẫu xác nhận một cách đi khả thi về động học. Tính bắt buộc của việc đổi số theo mọi quỹ đạo chưa được chứng minh bằng tìm kiếm toàn cục. Tính khả thi khi bám quỹ đạo dưới động lực học thực của PhysX cũng cần đánh giá riêng. Một vài bố cục tổng hợp là local maneuver có các nhánh phụ; chưa phải bài toán lập kế hoạch mê cung toàn cục.

Mỗi reset lấy layout độc lập qua Tensor. Phân phối nhóm mặc định 20/25/20/15/5/15, chuẩn hóa trên các nhóm và ID còn đủ điều kiện. Các biến thể trong ID đồng xác suất. Train và eval dùng dải seed khác nhau. `layout_seed` cố định bank; `--seed` điều khiển RNG rollout. `randomize_on_reset=false` gán thứ tự bank cố định. Bộ đánh giá xoay cohort giữa các lượt để tăng độ phủ layout.

## Observation và điều kiện hoàn thành

| Chế độ | Actor | Critic |
|---|---:|---:|
| Raw | 194 | 365 |
| Raw + footprint | 218 | 389 |
| Raw + swept | 234 | 405 |
| Raw + footprint + swept | 258 | 429 |

Raw Mixed dùng 188 chiều baseline cộng scan age và 5 chiều goal command. Năm chiều command gồm XY tương đối, sin/cos sai số hướng và cờ có command. Auto-exit nhận command bằng 0. Goal do nhiệm vụ cấp, sau đó tọa độ tương đối được cập nhật bằng encoder và yaw tích phân IMU. Actor vẫn xuất cặp action liên tục. Critic có thêm 171 chiều cho ground truth, loại layout, feasibility và tám obstacle gần nhất có padding/mask.

Footprint chia tám sector, mỗi sector có khoảng hở, bề rộng aperture đo giữa hai cạnh và tỷ lệ tia thiếu. Swept kiểm tra năm góc lái theo hai chiều, dùng giới hạn curvature mà ActionManager đã giải từ các khớp hiện hành. Mỗi quỹ đạo xuất khoảng tiến cho đến vật cản quan sát được, clearance nhỏ nhất, cờ có dấu hiệu có thể đi và bất định. Warp kiểm tra toàn footprint với điểm dựng từ range/bearing; coverage đọc riêng. Tia bão hòa là bằng chứng hạn chế ở một hướng. Vật cản mỏng nằm giữa tia hoặc ngoài mặt phẳng quét có thể bị bỏ sót. Kết quả là dự đoán cho Actor, không phải lệnh lái hoặc chứng chỉ an toàn.

Success yêu cầu đi qua các waypoint có thứ tự nếu được giao, đến điểm bàn giao và lái tiến ổn định với sai số heading dưới 15°, speed từ 0,10 m/s, lệnh lái trong ±8° và đủ clearance phía trước. Collision PhysX có ưu tiên, timeout giữ semantics truncation. Với từng layout, có thể có giới hạn vùng riêng, ví dụ không vòng ra phía sau đoạn hành lang bị chặn. Safe stop là kết quả đánh giá riêng trong nhóm bị chặn hoặc thiếu quan sát, tính ở episode timeout khi đã di chuyển ít nhất 0,20 m và đứng yên ít nhất 0,75 s.

| Reward | Weight | Mixed |
|---|---:|---|
| Front Clearance Progress | +1 | Chênh lệch scan liên tiếp khi có hit phía trước, corridor phù hợp và đang tiến đến goal |
| Heading Progress | +36 | Sai số góc giảm về hướng waypoint hiện hành |
| Exit Forward Speed | +8 | Tiến theo hướng thoát khi quỹ đạo tiến ngắn đủ clearance |
| Stalled Penalty | +0,75 | Phạt tốc độ tiến/lùi và quay nhỏ |
| Safety Zone Penalty | +5 | Vùng an toàn quanh footprint |
| Time Penalty | +0,5 | Chi phí theo thời gian |
| Collision | −35 | Một lần mỗi sự kiện |
| Out of Region | −30 | Một lần mỗi sự kiện |
| Success | +50 | Một lần mỗi sự kiện |
| Goal Progress | +4 | Chênh khoảng cách đến waypoint |
| Traversable Clearance Progress | 0 mặc định | Bật bằng `env.rewards.traversable_clearance_progress.weight=...` |

## Domain randomization

Các trường `env.domain` có thể bật độc lập. Nhiễu/bias encoder và IMU cơ sở đọc từ config QCar. Drift, noise, các bounds LiDAR, tốc độ động cơ, trễ servo, backlash, ma sát, khối lượng, CoM và gain bổ sung là tham số thử nghiệm. Không tự bật đồng loạt. Ví dụ `'env.domain.lidar_dropout=[0.0,0.015]'`. Trễ tính bằng physics step 10 ms, từ 0 đến 5. Motion delay được mô hình ở lệnh, với vòng đệm riêng từng kênh. Ma sát mặt sàn lấy một mẫu mỗi lần tạo scene vì đang dùng chung một ground plane. Vật cản ngoài mặt phẳng chỉ xuất hiện trong collider nếu tia thật không giao với mesh; không có ray nhân tạo bổ sung.

## Chạy

```bash
cd /home/cuong/isaaclab/IsaacLab
conda activate env_isaaclab
source /home/cuong/isaacsim/setup_conda_env.sh
```

Kiểm tra từng ID, ví dụ C09.

```bash
./isaaclab.sh -p scripts/qcar/mixed.py --mode verify --types C09 \
  --num_envs 1 --headless --device cpu
```

Play trực quan checkpoint Mixed, đổi ID theo môi trường cần xem.

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-QCar-Mixed-v0 \
  --num_envs 1 --device cpu --real-time --checkpoint /absolute/path/model.pt \
  'env.environment.enabled_types=[C09]' env.environment.mode=single env.environment.split=eval \
  agent.device=cpu env.sim.use_fabric=false
```

Train riêng nhóm hoặc ID. Giữ nguyên profile observation giữa train và play.

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-QCar-Mixed-v0 \
  --num_envs 256 --device cuda:0 --headless 'env.environment.enabled_groups=[B]'

./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-QCar-Mixed-v0 \
  --num_envs 64 --device cuda:0 --headless env.environment.mode=single 'env.environment.enabled_types=[B10]'

./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-QCar-Mixed-v0 \
  --num_envs 256 --device cuda:0 --headless

tensorboard --logdir logs/rsl_rl/qcar_mixed
```

Đánh giá seed giữ riêng và xuất metrics theo ID. `--episodes` là số cohort liên tiếp, mỗi cohort có tối đa `--num_envs` episode. Lấy đủ cohort nếu muốn đi qua toàn bộ bank.

```bash
./isaaclab.sh -p scripts/qcar/mixed.py --mode evaluate \
  --checkpoint /absolute/path/model.pt --split eval --seed 7103 \
  --num_envs 32 --episodes 10 --headless --device cuda:0 --output eval_qcar_mixed.json
```

Dùng `--evaluation-class sensor_limited` hoặc `--evaluation-class infeasible` cho tập riêng; thêm `--types` hoặc `--groups` để thu hẹp. Giá trị `--observations raw|footprint|swept|both` phải phù hợp với checkpoint. Cấu hình train tương ứng bằng hai khóa bool `env.perception.footprint_aware` và `env.perception.swept_footprint`. Dùng `--mode benchmark --split train --num_envs 64 --steps 24` để đo throughput mô phỏng.

## Kết quả kiểm tra trên máy hiện tại

Isaac Lab 2.3.2, Isaac Sim 5.1.0-rc.19, Warp 1.12.1 và RSL-RL 5.0.1. Máy dùng RTX 3050 Laptop 4 GB.

| Kiểm tra | Kết quả |
|---|---|
| Catalog train/eval và nhân chứng động học | Bank mặc định 296 biến thể trước phân loại. Train giữ 240 biến thể thuộc 61 ID. Eval bao phủ 74 ID |
| Sensor codes và swept footprint tĩnh | Qua. Bao gồm cửa đủ rộng, cửa chật, tâm xe lọt nhưng góc thân va chạm, và đi thẳng được nhưng lái cong sẽ va chạm |
| Raw, footprint, swept, combined | Cả bốn qua kiểm tra kích thước, finite output, reset cục bộ và cách ly Actor khỏi ground truth |
| Pose mục tiêu, waypoint, thưởng/kết thúc | Qua. Lùi, quay sai hướng, đứng yên ở đích, bàn giao sau tiến ổn định, ngoài vùng, timeout và reset state |
| Domain flags | Qua kiểm tra reset và một cấu hình kết hợp trễ LiDAR, góc, dropout, trễ lái, backlash, ma sát, mass, CoM, motor, gains. Các phạm vi trên xe thật còn cần hiệu chuẩn |
| Tương tác thật trong PhysX | Qua. C01 va ở khe hẹp, C02 đi qua khe đủ rộng, E03 va vào vật cản thấp không xuất hiện trong tia trước |
| Cua trái/phải | Qua. Bộ điều khiển tham chiếu bám quỹ đạo và lái trọn B01/B02. Policy PPO smoke chưa học được thao tác này |
| Kiểm tra scene 74 ID trên CPU | Qua với seed eval 7103. Sai số trung vị theo layout lớn nhất giữa range và kiểm tra ray độc lập khoảng 0,000023 m. Có kiểm tra collider pose, quét tuần tự, timestamp, sequence và reset một env |
| Pytest | Mixed 10/10 và baseline chữ U 12/12 trên CPU |
| Smoke PPO | 2 iteration, 16 env GPU, rollout 1.024 mẫu mỗi iteration. Loss hữu hạn, lưu model_0.pt và model_1.pt |
| Nạp và export Actor | Qua. Nạp lại model_1.pt, TorchScript suy luận khớp Actor. Eval ba ID ngoài seed train, A01/B01 timeout, E03 collision, 0/3 success |

### Performance headless

Samples/s là số transition thu được nếu mỗi bước policy chạy cả batch, đo khi chưa cập nhật PPO. Physics/s là số lần bước PhysX của toàn scene mỗi giây. CPU % tính theo thời gian tiến trình trên số lõi sử dụng, nên có thể vượt 100%. VRAM và GPU % là đỉnh NVML trong phiên, gồm khởi tạo. Thời gian từng thành phần là trung bình với đồng bộ CUDA khi đo. Reset đo khi reset cả batch.

| Env | Physics/s | Samples/s | VRAM MiB | GPU % | CPU % | LiDAR update ms | Obs ms | Reward ms | Reset ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 174.5 | 17.4 | 2307 | 47 | 137 | 0.47 | 3.47 | 0.99 | 4.05 |
| 16 | 153.8 | 246.1 | 2307 | 53 | 134 | 0.52 | 3.43 | 0.97 | 3.76 |
| 64 | 129.4 | 828.3 | 2522 | 58 | 135 | 0.60 | 3.48 | 1.02 | 4.01 |
| 256 | 84.8 | 2171.7 | 2741 | 69 | 129 | 0.71 | 3.60 | 0.98 | 4.55 |
| 512 | 62.5 | 3197.8 | 3009 | 100 | 130 | 0.79 | 3.73 | 0.98 | 5.29 |

PPO smoke của 16 env đo được khoảng 207 và 225 steps/s qua hai iteration. Mốc 256 được đo lại tuần tự sau một lần Kit gặp lỗi trong lúc hai tiến trình cùng chạy. Mốc 512 đã được đo với setup đủ lâu và cấu hình lọc obstacle cuối cùng. Mốc 1.024 trở lên chưa chạy vì GPU đã đạt đỉnh 100% ở 512 và máy có 4 GB VRAM. Benchmark không đo tốc độ render GUI.

Giới hạn cần theo dõi khi training dài hơn gồm khả năng học đổi số, bố cục held-out, tỷ lệ va chạm và safe stop ở nhóm thiếu quan sát. Chứng nhận trước khi spawn dùng hình học và động học Ackermann, không suy ra tỷ lệ học hay bám đường tốt trong mọi điều kiện ma sát. Điểm quét tuần tự dùng range/bearing trong hệ LiDAR theo danh định, chưa bù chuyển động từng tia. Dữ liệu cuối từng ID ghi trong JSON khi chạy evaluate.
