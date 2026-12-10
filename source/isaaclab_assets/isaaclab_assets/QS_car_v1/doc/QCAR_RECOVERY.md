# QCar Recovery

`Isaac-QCar-Recovery-v0` dùng PPO để chỉnh tư thế xe khi bộ lập quỹ đạo cục bộ bị kẹt. Task và thư mục checkpoint `logs/rsl_rl/qcar_recovery` riêng với `Isaac-QCar-Mixed-v0`.

## Bố cục

| ID | Mô tả |
|---|---|
| A02 | Chữ U hẹp, đầu xe sát vách chắn |
| A07 | Chữ U có thành xiên |
| A10 | Khe cụt dài có vách liền và khoảng quay phía sau |
| A11 | Chữ U có hai thành cong dạng đoạn thẳng |
| A12 | Chữ U có vách gấp khúc và góc bất đối xứng |
| B01 | Cua trái gắt, đầu xe ban đầu chĩa về vách ngoài |
| B02 | Cua phải gắt, đầu xe ban đầu chĩa về vách ngoài |
| B12 | Khe đỗ giữa hai dãy thùng, phải lùi ra để quay |
| C09 | Khe thẳng phía trước 0,13–0,19 m, hẹp hơn thân xe 0,208 m |
| D12 | Các thùng chắn trước, trái và phải, cửa mở phía sau |
| F05 | Khe dài có khe giả phía trước, nối với khoang quay nhiều điểm phía sau |

Mặc định có 8 biến thể mỗi loại ở tập train. Mỗi spawn phải có một quỹ đạo Ackermann lùi hợp lệ theo hình bao có biên an toàn. Bộ sinh loại các spawn có quỹ đạo tiến 0,90 m hợp lệ trong bộ ứng viên thẳng, cung tròn, cung rồi thẳng và hai cung nối tiếp. Đây là chứng nhận theo bộ ứng viên hữu hạn. Các cảnh dùng chung pool collider và Warp LiDAR của Mixed, xoay ngẫu nhiên, nhiều cảnh có ảnh gương, mỗi xe reset riêng. Tập eval đổi seed hình học và không dùng lại biến thể train.

A10, B12 và F05 có khe rộng **0,34–0,395 m** và sâu **0,86–1,50 m**. Khe đủ cho thân xe rộng 0,208 m lùi qua. Toàn bộ thân xe dài 0,410 m không xoay ngang được khi còn nằm trong phần khe có hai vách. Các bố cục này chiếm khoảng 51% lượt lấy mẫu mặc định. Mỗi biến thể có quỹ đạo lùi vào khoang quay đã kiểm tra với hình bao Ackermann.

## Handoff và reward

Actor có 189 giá trị quan sát gồm 180 bin LiDAR, encoder, gyro, yaw tương đối, góc lái đã ra lệnh, action trước đó, scan ready và scan age. Critic có 356 giá trị gồm input Actor và 167 giá trị đặc quyền. Action vẫn là lệnh vận tốc và góc lái Ackermann.

Ở chế độ Recovery gốc, mô phỏng ghi nhận handoff khi xe đã lùi ít nhất 0,12 m, hướng xe đã đổi ít nhất 30°, và có quỹ đạo tiến 0,90 m với hình bao thân xe thông suốt. Hướng cuối của quỹ đạo lệch ít nhất 60° so với hướng đang bị chặn lúc đầu. Xe có scan mới và giảm tốc lùi về tối đa 0,10 m/s trong 3 policy step liên tiếp. Va chạm hoặc vượt vùng nhiệm vụ loại trừ thành công. Ngưỡng là cấu hình thử nghiệm cho nhiệm vụ recovery. Trên QCar thật, bộ điều phối cần thử lập lại đường và xác nhận quỹ đạo trước khi trả quyền điều khiển cho planner.

| Reward | Trọng số |
|---|---:|
| Tiến triển khoảng trống trước đầu xe, −20° đến +20° | 1,0 |
| Tiến triển đổi hướng về phía lối ra | 36,0 |
| Vận tốc tiến về lối ra khi hành lang phía trước thông | 8,0 |
| Phạt đứng yên | 0,75 |
| Phạt vùng an toàn LiDAR | 5,0 |
| Phạt thời gian | 0,5 |
| Va chạm | −35 mỗi sự kiện |
| Vượt vùng | −30 mỗi sự kiện |
| Handoff | +50 mỗi sự kiện |

Recovery dùng bộ reward của bản chữ U, đối chiếu với `logs/rsl_rl/qcar_v1/2026-12-04_17-53-29_recovery_ppo_cpu/params/env.yaml`. Tiến triển hướng dùng cùng công thức của baseline với hướng lối ra của bố cục hiện tại. Tiến triển khoảng trống giữ tỷ lệ 70% trung bình và 30% nhỏ nhất giữa hai scan liên tiếp đủ dữ liệu. Profile LiDAR Recovery để bin mất tia ở trạng thái thiếu dữ liệu, vì vậy những scan có bin thiếu trong vùng trước sẽ không được so sánh cho term này.

## Handoff yêu cầu tiến thẳng

Bật bằng `env.safe_handoff.enabled=true`. Xe phải lùi ít nhất 0,12 m, hướng đầu xe lệch tối đa 15° so với hướng lối ra của cảnh và đi thẳng được 0,90 m từ tư thế hiện tại với biên hình bao 4 cm mỗi phía. Với chữ U, hướng ra là chiều từ đáy đến miệng ngõ cụt. Với B01 và B02, hướng ra theo nhánh hành lang sau góc cua. Hướng được lấy từ đoạn thẳng cuối của quỹ đạo chứng nhận bố cục. Actor chỉ nhận cảm biến và lịch sử lệnh.

Trong 3 policy step liên tiếp, xe có scan mới, tốc độ ngang mặt đất tối đa 0,10 m/s, tốc độ quay đầu tối đa 0,30 rad/s, và cả góc bánh lái thực tế lẫn góc lái đã ra lệnh nằm trong ±8°. Xe có thể dùng cung cua để chỉnh tư thế trong episode. Episode thành công khi hành lang tiến thẳng đã mở và xe ổn định.

Trong A10, B12 và F05, để kết thúc episode thành công, xe phải nằm ngoài khe, hướng ra phía khoang quay và đủ chỗ tiến thẳng. `Recovery/backed_out_rate` theo dõi tỷ lệ episode khe hẹp đã lùi ra đủ, kể cả khi quay đầu chưa hoàn thành.

Lệnh dưới đây train từ đầu và lưu vào một run mới.

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-QCar-Recovery-v0 --num_envs 64 --headless --device cuda:0 \
  --seed 42 --max_iterations 100 --run_name recovery_original_rewards \
  env.safe_handoff.enabled=true \
  env.sim.physx.gpu_max_rigid_contact_count=262144 env.sim.physx.gpu_max_rigid_patch_count=65536
```

Khi Play với checkpoint mới, thêm `env.safe_handoff.enabled=true` vào lệnh Play. Khi đánh giá bằng `scripts/qcar/mixed.py`, thêm `--recovery --safe-handoff`. Trong chế độ này mọi handoff thành công đều được ghi vào `straight_handoff_rate`.

Để xem đúng ba loại khe mới, thêm `env.environment.enabled_types='[A10,B12,F05]'` khi Play. Khi đánh giá ba loại này, dùng `--types A10 B12 F05 --num_envs 12 --episodes 1 --split eval` và đọc `backed_out_rate` cùng `straight_handoff_rate`.

### Kết quả lượt train khe hẹp

`logs/rsl_rl/qcar_recovery/2026-12-05_11-12-40_recovery_reverse_out_trial/model_99.pt` dùng reward thử nghiệm trước khi khôi phục bộ chữ U. Checkpoint được train từ đầu, 100 iteration với 64 xe, tương đương 409.600 policy transition. Hai lượt đánh giá GPU dùng seed bố cục 7103 và 81230.

| Loại khe | Lùi ra khỏi khe | Handoff đi thẳng | Va chạm |
|---|---:|---:|---:|
| A10 | 7/8 | 0/8 | 0/8 |
| B12 | 7/8 | 0/8 | 1/8 |
| F05 | 8/8 | 0/8 | 0/8 |

Trong 24 lượt khe hẹp có 22 lượt lùi ra, 1 va chạm và 23 timeout. Checkpoint cũng chưa có handoff trong 32 lượt còn lại của các cảnh cũ. Bảy bài kiểm thử môi trường đạt, bao gồm điều khiển lùi tham chiếu trên ba loại khe trong PhysX. Lượt thử xác nhận policy đã học phần lùi, còn bước quay hẳn và ổn định tư thế chưa đạt tiêu chí bàn giao trên tập đánh giá.

## Định dạng LiDAR cho recovery

`sensors/lidar_bins.py` gom mẫu `heading_rad, distance_m, quality` theo lô SDK. Công thức đổi góc là `theta_body = -(heading_rad - 1.714923639134896)`. Trục X tiến, Y trái, bin 0 ở hướng trước. Chọn phản hồi gần nhất có quality ≥ 1 trên mỗi bin 2°. Dữ liệu mất hoặc ngoài dải đọc 8 m là 0, phản hồi gần bão hòa ở 0,20 m và phản hồi từ 5–8 m bão hòa ở 5 m. Actor chia khoảng cách cho 5 m.

Mô phỏng quét theo chiều góc thân xe giảm dần, 18 tia mỗi physics step, 10 vòng/s và 10 bước Actor/s. Profile thử nghiệm lấy thiếu 20–27% bin và trễ phát 10–50 ms, tham chiếu độ phủ bin thô và nhịp lô SDK trong log cũ. Xe giữ action 0 khi chưa có scan hoặc tuổi scan vượt 0,18 s. Nhịp lô SDK trung vị 47–48 ms chưa xác định tốc độ vòng quay cơ học, jitter và tỷ lệ mất phản hồi độc lập của thiết bị thật. Các tham số phát gói cần đối chiếu với log raw mới trên QCar trước khi chạy thực tế.

## Chạy

Các lệnh chạy từ root IsaacLab với môi trường Isaac Lab đã kích hoạt. Xem checkpoint trong `logs/rsl_rl/qcar_recovery`.

```bash
CHECKPOINT=logs/rsl_rl/qcar_recovery/2026-12-05_08-03-47_recovery_lidar_v0/model_99.pt

./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-QCar-Recovery-v0 --num_envs 64 --headless --device cuda:0 \
  --seed 42 --max_iterations 100 --run_name recovery_lidar_v0 \
  env.sim.physx.gpu_max_rigid_contact_count=262144 env.sim.physx.gpu_max_rigid_patch_count=65536

./isaaclab.sh -p scripts/qcar/mixed.py --recovery --mode verify \
  --device cpu --headless --num_envs 8 --split eval --seed 7103

./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-QCar-Recovery-v0 --num_envs 1 --device cpu --real-time \
  --checkpoint "$CHECKPOINT" agent.device=cpu env.sim.use_fabric=false \
  env.environment.split=eval env.environment.randomize_on_reset=true

./isaaclab.sh -p scripts/qcar/mixed.py --recovery --mode evaluate \
  --checkpoint "$CHECKPOINT" --device cpu --headless \
  --num_envs 16 --episodes 2 --split eval --seed 7103

tensorboard --logdir logs/rsl_rl/qcar_recovery
```

Để Play một loại, thêm `env.environment.enabled_types='[B01]'`. Để đánh giá một loại, thêm `--types B01`.

## Kết quả checkpoint đầu tiên

PPO hoàn thành 100 iteration với 64 xe song song, tổng cộng 409.600 policy transition. Lượt eval CPU dùng seed 7103 và 32 bố cục chưa đưa vào train. Có 27 handoff, 5 timeout và 0 va chạm PhysX.

| Loại | Handoff | Timeout |
|---|---:|---:|
| A02 | 3/4 | 1 |
| A07 | 4/4 | 0 |
| A11 | 4/4 | 0 |
| A12 | 4/4 | 0 |
| B01 | 3/4 | 1 |
| B02 | 3/4 | 1 |
| C09 | 4/4 | 0 |
| D12 | 2/4 | 2 |

A02 và D12 vẫn có nhiều lần đổi chiều, trung bình lần lượt là 38,25 và 33 lần mỗi episode. B01 có một mẫu mà hình bao chữ nhật ước tính lấn vào vật cản khoảng 2 cm dù PhysX không ghi va chạm. Kết quả đo từ mô phỏng. Phần bàn giao với planner và LiDAR thực trên QCar vẫn cần xác nhận.
