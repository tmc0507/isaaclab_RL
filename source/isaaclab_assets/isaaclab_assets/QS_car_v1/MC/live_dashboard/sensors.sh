#!/usr/bin/env bash
# Temporary launch of the stock gateway and native LiDAR with sensor taps.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${QCAR_CONTROL_ROOT:-/home/nvidia/ground_control_station_2027}
runtime=/run/qcar-rl-dashboard
if [[ ${1:-} != --take-over || $EUID != 0 ]]; then
  echo 'Park QCar and end manual/navigation control first. Then run sudo bash sensors.sh --take-over.' >&2
  exit 2
fi
test -f "$root/control/server.py"
test -x "$root/firmware/bin/io"
test -x "$here/sensor_tap.py"
exec 9>/run/lock/qcar-rl-dashboard.lock
flock -n 9
install -d -m 0755 "$runtime"
umask 022
services=(railab-slam-python.service qcar-slam-map.service qcar-phone.service)
paused=()
children=()
cleanup() {
  trap - EXIT INT TERM
  if ((${#children[@]})); then
    kill -TERM "${children[@]}" 2>/dev/null || true
    wait "${children[@]}" 2>/dev/null || true
  fi
  rm -f "$runtime"/{board,lidar}.{json,tmp}
  for ((i=${#paused[@]}-1; i>=0; i--)); do
    systemctl start "${paused[i]}" || echo "Could not restore ${paused[i]}" >&2
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for service in "${services[@]}"; do
  if systemctl is-active --quiet "$service"; then
    systemctl stop "$service"
    paused+=("$service")
  fi
done
rm -f "$runtime"/{board,lidar}.{json,tmp} "$runtime/raw_board.csv"
export QCAR_NATIVE_DRIVER="$root/firmware/bin/io"
"$here/sensor_tap.py" lidar &
children+=("$!")
/usr/bin/python3 -B -u "$root/control/server.py" --enable-drive \
  --binary "$here/sensor_tap.py" --odometry "$runtime/odometry.csv" &
children+=("$!")
echo 'Sensor session started. Keep the car stationary during gyro calibration. Ctrl+C restores previous services.'
wait -n
