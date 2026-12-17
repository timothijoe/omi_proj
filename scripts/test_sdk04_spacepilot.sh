#!/usr/bin/env bash
# Independent SDK04 receiver / SpacePilot check, without camera or policy.
set -eo pipefail
sdk04_test_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$sdk04_test_root"
sdk04_action="${1:---help}"
if (($#)); then shift; fi
case "$sdk04_action" in
  -h|--help)
    cat <<'EOF'
用法：bash scripts/test_sdk04_spacepilot.sh {receiver|mouse|preview|build}
  build     构建已适配SDK04的ROS接收端，不连接机器人
  receiver  终端1：连接A臂、设置现有TCP/工具并进入关节阻抗模式
  mouse     终端2：沿用03版六轴设置；Menu按住移动，最高15mm/s、3度/s
  preview   只查看3D鼠标输入，不连接ROS或机器人
测试使用独立ROS域115，不启动相机或BC/RL。
Home、Ctrl取消、夹爪键沿用已有映射；receiver沿用原100mm包络和2度单步限制。
EOF
    exit 0 ;;
  build) exec bash scripts/robot_controller.sh build ;;
  receiver|mouse|preview) ;;
  *) echo '未知操作，参见 --help' >&2; exit 2 ;;
esac
source "$sdk04_test_root/scripts/env_ros.sh"
export PYTHONPATH="$sdk04_test_root/src${PYTHONPATH:+:$PYTHONPATH}"
export ROS_DOMAIN_ID=115 ROS_LOCALHOST_ONLY=0 ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
export OMI_SDK04_DIR="${OMI_SDK04_DIR:-$sdk04_test_root/local/vendor/sdk00040800}"
if [[ "$sdk04_action" == receiver ]]; then
    source "$sdk04_test_root/local/ros2/robot_controller_ws/install/local_setup.bash"
    echo 'SDK04 A臂接收端：原关节阻抗/TCP设置，100mm包络，等待3D鼠标输入。'
    exec ros2 launch arm_delta_cmd delta_ctrl.launch.py \
        "sdk04_dir:=$OMI_SDK04_DIR" \
        robot_ip:=192.168.14.190 arm:=A connect_on_start:=true motion_authorized:=true \
        delta_topic:=/omi/action/decision manual_delta_topic:=/omi/sdk04_test/manual_decision \
        delta_frame:=base ctrl_rate:=200.0 max_step_deg:=2.0 envelope_radius_mm:=100.0 \
        start_mode:=3 calib_mode:=measure motion_diagnostics:=true \
        'tool_xyzabc:=[5.0,0.0,200.0,-180.0,-90.0,0.0]' \
        'tool_dynamic_params:=[1.3,0.0,0.0,70.0,0.0,0.0,0.0,0.0,0.0,0.0]' \
        publish_root_tf:=none "$@"
fi
sdk04_mouse_flags=()
if [[ "$sdk04_action" == mouse ]]; then
    sdk04_mouse_flags+=(--execute --topic /omi/sdk04_test/manual_decision)
fi
echo '沿用03版设置：按住Menu移动，六轴控制，15mm/s、3度/s；Home与夹爪键恢复。'
exec "${VENV_PYTHON:-$sdk04_test_root/.venv/bin/python}" scripts/spacepilot_test.py \
    "${sdk04_mouse_flags[@]}" --enable-button 0 --enable-mode hold \
    --speed-mm-s 10 --rotation-deg-s 10 --translation-scale 1.5 --rotation-scale 0.3 \
    --rate 10 --deadzone 18 --mode all \
    --spacepilot-map "$sdk04_test_root/local/spacepilot/hil_buttons.json" "$@"
