#!/usr/bin/env bash
# Human demonstration observer; never starts/stops the robot receiver.
set -eo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
action="${1:---help}"; if (($#)); then shift; fi
if [[ "$action" == --help || "$action" == -h ]]; then
cat <<'EOF'
用法：bash scripts/a_insertion_collect.sh {observe|preview|replay|online|mouse|buttons|shadow|policy|learn|audit|reexport|monitor} [参数]
  observe --output DIR [--start-sensors] [--no-raw-bag] [--port 8767]
      常驻三路观测、A系状态、网页采集按钮和T_E_A重估；不启动接收端、不发布动作。
      默认录原始MCAP。--start-sensors只启动缺少发布者的头部/腕部/触觉流，复用已运行流。
  preview --output DIR [--start-sensors] [--duration 10]
      只读现场预览；不录回合、不发布控制事件。
  replay --output DIR --capture SAVED_POSITION [--port 8767]
      已保存图像的离线界面与重估演示；不访问设备、不生成真实训练示范。
  mouse --run DIR [鼠标原有参数]
      用户手动启动原3D鼠标发送器的记录模式：增加命令ID/回执与回合按键事件。
      仍需原启用键才运动；Home/夹爪操作沿用原设置。请先停止其他鼠标/策略发送器。
  buttons --run DIR
      只读现场预览的数字2校准键桥接，不发布任何运动；出现动作发送器就自动退出。
  online [observe参数]
      记录人工/策略接受动作；不自行启动策略或训练。
  shadow --run DIR --checkpoint FILE --output DIR
      只读影子推理，无运动发布；--probe-shadow为零动作软件探针。
  policy --run DIR --checkpoint FILE --qualification FILE --output DIR
      显式执行入口，必须通过数据/系统/检查点资格门；未验收时拒绝。
  learn --config FILE --demos DIR --online-run DIR --initial-learner FILE --initial-policy FILE --backbone FILE --output DIR
      显式后台学习入口；training_ready=false或真实数据未验收时拒绝。
  audit --run DIR [--output FILE] [--strict]
      纯离线数据审计，不训练、不连接设备。
  monitor --target-file FILE [--port 8772]
      独立只读统计页：成功/失败/接管/更新与已加载版本；不连接设备或控制机器人。
  prepare-bc --run QUALIFIED_RUN [--run ANOTHER_RUN] --output NEW_DIR [--latest 10]
      只读审核并链接真实成功示范，拒绝重复计数和混用profile；不启用训练门。
  evaluate-bc --checkpoint FILE --episodes DIR --training-report FILE --output NEW_DIR --device cuda
      离线整回合留出评估，与零动作基线比较；不发机器人动作、不训练。
  online --commissioning [observe参数]
      独立硬件接管验收记录，不作为BC/RL数据源；执行另需一次性限时授权。
  reexport --run CLOSED_RUN --output NEW_DIR --profile FILE --timing-profile FILE
      从真实原始JPEG离线对齐和重裁，保留原动作/状态/触觉；候选时序不自动获得资格。
  --start-cameras 仅启动缺失相机读流，适用于机器人离线时的预览。
  --regrasp-reference FILE 显式选用有来源哈希的标记外观参考；不改相机/模块几何。
网页默认 http://127.0.0.1:8767 。接收端需要当前新增的回执参考关节字段；旧运行实例不会热更新。
EOF
exit 0
fi
if [[ "$action" == audit ]]; then
    export PYTHONPATH="$root/src:$root${PYTHONPATH:+:$PYTHONPATH}"
    exec .venv/bin/python -m omi_hil_rl.a_insertion.audit "$@"
fi
if [[ "$action" == monitor ]]; then
    export PYTHONPATH="$root/src:$root${PYTHONPATH:+:$PYTHONPATH}"
    exec .venv/bin/python -m omi_hil_rl.a_insertion.monitor "$@"
fi
if [[ "$action" == prepare-bc ]]; then
    export PYTHONPATH="$root/src:$root${PYTHONPATH:+:$PYTHONPATH}"
    exec .venv/bin/python -m omi_hil_rl.a_insertion.dataset_tools prepare "$@"
fi
if [[ "$action" == evaluate-bc ]]; then
    export PYTHONPATH="$root/src:$root${PYTHONPATH:+:$PYTHONPATH}"
    exec "${CUDA_PYTHON:-$root/.venv/bin/python}" -m omi_hil_rl.a_insertion.dataset_tools evaluate "$@"
fi
if [[ "$action" == reexport ]]; then
    source scripts/env_ros.sh
    export PYTHONPATH="$root/src:$root:$PYTHONPATH"
    exec .venv/bin/python -m omi_hil_rl.a_insertion.reexport "$@"
fi
if [[ "$action" == learn ]]; then
    export PYTHONPATH="$root/src:$root${PYTHONPATH:+:$PYTHONPATH}"
    exec "${CUDA_PYTHON:-$root/.venv/bin/python}" -m omi_hil_rl.a_insertion.learner_worker "$@"
fi
if [[ "$action" == shadow || "$action" == policy ]]; then
    source scripts/env_ros.sh
    export PYTHONPATH="$root/src:$root:$PYTHONPATH"
    flags=();[[ "$action" != policy ]] || flags+=(--execute)
    exec .venv/bin/python -m omi_hil_rl.a_insertion.actor "${flags[@]}" "$@"
fi
if [[ "$action" == buttons ]]; then
    [[ "${1:-}" == --run && -f "${2:-}/run.json" ]] || { echo '需要 --run DIR，DIR/run.json必须存在' >&2; exit 2; }
    run="$2";shift 2
    source scripts/env_ros.sh
    export PYTHONPATH="$root/src:$root:$PYTHONPATH"
    exec .venv/bin/python -m omi_hil_rl.a_insertion.buttons --run "$run" "$@"
fi
if [[ "$action" == mouse ]]; then
    [[ "${1:-}" == --run && -f "${2:-}/run.json" ]] || { echo '需要 --run DIR，DIR/run.json必须存在' >&2; exit 2; }
    run="$2";shift 2
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get("mode")=="human_demonstration" and not d.get("offline_only") else "回放/预览/离线重导出会话不能连接动作发送器")' "$run/run.json"
    exec bash scripts/insertion_v2_teleop.sh mouse --demo-session "$run/run.json" --spacepilot-map "$root/configs/a_insertion_spacepilot_v1.json" "$@"
fi
online=0;[[ "$action" != online ]] || { online=1;action=observe; }
output="local/a_insertion/collections/$(date +%Y%m%d_%H%M%S)";capture='';start_sensors=0;start_cameras=0;raw_bag=1;port=8767;duration='';extra=()
while (($#)); do
 case "$1" in
 --output) output="$2";shift 2;; --capture) capture="$2";shift 2;;
 --start-sensors) start_sensors=1;shift;; --start-cameras) start_cameras=1;shift;; --no-raw-bag) raw_bag=0;shift;;
 --port) port="$2";shift 2;; --duration) duration="$2";shift 2;;
 --profile|--config|--friction|--payload|--force-profile|--timing-profile|--initial-grasp|--regrasp-reference|--marker-mount|--multirate-shadow|--multirate-shadow-device) extra+=("$1" "$2");shift 2;;
 --commissioning|--evaluation-only|--physical-start-only|--native-packets) extra+=("$1");shift;;
 *) echo "未知参数 $1" >&2;exit 2;;
 esac
done
[[ ! -e "$output" ]] || { echo "$output 已存在" >&2;exit 2; }
export PYTHONPATH="$root/src:$root${PYTHONPATH:+:$PYTHONPATH}"
cmd=(.venv/bin/python -m omi_hil_rl.a_insertion.observer --output "$output" --port "$port" "${extra[@]}")
[[ -z "$duration" ]] || cmd+=(--duration "$duration")
(( ! online )) || cmd+=(--online)
if [[ "$action" == replay ]]; then
 [[ -n "$capture" ]] || { echo 'replay需要--capture' >&2;exit 2; }
 exec "${cmd[@]}" --replay "$capture"
fi
[[ "$action" == observe || "$action" == preview ]] || { echo '未知操作，参见--help' >&2;exit 2; }
source scripts/env_ros.sh
export PYTHONPATH="$root/src:$root:$PYTHONPATH" ROS_DOMAIN_ID=115 ROS_LOCALHOST_ONLY=0 ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
logs="${output}_startup_logs";mkdir -p "$logs";pids=()
cleanup(){
 local pid
 for pid in "${pids[@]}"; do kill -INT -- "-$pid" 2>/dev/null || true;done
 for _ in {1..30}; do
  local running=0
  for pid in "${pids[@]}"; do if kill -0 "$pid" 2>/dev/null; then running=1;fi;done
  ((running)) || break
  sleep .1
 done
 for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true;done
 wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
start(){ local name="$1";shift; setsid "$@" >"$logs/$name.log" 2>&1 & pids+=("$!"); }
present(){ ros2 topic info "$1" 2>/dev/null | grep -Eq 'Publisher count: [1-9]'; }
if ((start_sensors || start_cameras)); then
 if ! present /omi/head_stereo/jpeg; then start head .venv/bin/python -m attention_insertion.vision.head_stereo_node --exposure 2500 --brightness 0;fi
 if ! present /omi/wrist/color/jpeg; then start wrist bash scripts/start_daimon_live.sh camera --image-mode roi --wrist-jpeg --transport network --no-rviz;fi
 if ((start_sensors)) && { ! present /omi/tactile_grid24x16/a/deformation || ! present /omi/tactile_grid24x16/b/deformation; }; then
  # The tactile launcher owns both fingers; never start a second pair over a partial pair.
  if ! present /omi/tactile_grid24x16/a/deformation && ! present /omi/tactile_grid24x16/b/deformation; then
   start tactile bash scripts/start_daimon_live.sh tactile --transport network --publish-raw --no-rviz
  else echo '触觉仅一侧已发布，先复用现有进程，不重复连接两指。';fi
 fi
fi
if [[ "$action" == preview ]]; then cmd+=(--preview-only);raw_bag=0;fi
if ((raw_bag)); then cmd+=(--require-raw-bag);fi
start observer "${cmd[@]}";observer_pid="${pids[${#pids[@]}-1]}"
for _ in {1..100}; do
 [[ -f "$output/run.json" ]] && break
 kill -0 "$observer_pid" 2>/dev/null || { cat "$logs/observer.log";exit 1; }
 sleep .1
done
if ((raw_bag)); then
 [[ -f "$output/run.json" ]] || { echo '观测端启动超时';exit 1; }
 # Subscribing to an idle observer also makes it assemble full policy packets.
 # Record this run's operator/control/observation topics and the shared sensors.
 run_pattern="$(.venv/bin/python -c 'import json,re,sys; print(re.escape(json.load(open(sys.argv[1]))["run_id"]))' "$output/run.json")"
 regex="^/(tj/info/sdk_feedback|omi/action/.*|omi/sdk04_test/manual_decision|omi/a_insertion/${run_pattern}/.*|omi/head_stereo/.*|omi/wrist/(color/jpeg|metadata|status)|omi/tactile.*|camera/camera/.*|tf_static)$"
 recorder_name="$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["recorder_service"].lstrip("/"))' "$output/run.json")"
 start raw_bag ros2 bag record --start-paused --node-name "$recorder_name" -s mcap --storage-preset-profile zstd_fast --max-cache-size 268435456 -e "$regex" -o "$output/raw_bag"
 bag_pid="${pids[${#pids[@]}-1]}"
 for _ in {1..50}; do
  kill -0 "$bag_pid" 2>/dev/null || { cat "$logs/raw_bag.log";exit 1; }
  [[ -d "$output/raw_bag" ]] && break
  sleep .1
 done
 [[ -d "$output/raw_bag" ]] || { echo '原始数据记录器未就绪';exit 1; }
 .venv/bin/python -c 'import json,sys; from pathlib import Path; Path(sys.argv[1]).write_text(json.dumps({"pid":int(sys.argv[2])}))' "$output/raw_recording.json" "$bag_pid"
fi
printf '网页 http://127.0.0.1:%s\n会话 %s\n日志 %s\n' "$port" "$output" "$logs"
wait "$observer_pid"
