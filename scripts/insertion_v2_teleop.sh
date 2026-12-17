#!/usr/bin/env bash
# Insertion v2 field test: left-arm receiver + 3D mouse, and A-point checks against the images.
set -eo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
action="${1:---help}"
if (($#)); then shift; fi
stamp="$(date +%Y%m%d_%H%M%S)"
case "$action" in
  -h|--help)
    cat <<'EOF'
用法：bash scripts/insertion_v2_teleop.sh {receiver|mouse|save-home|show-a|show-module|measure-a|wrist-a|auto-a|marker-detect|marker-cal|marker-a|head-aim} [额外参数]
  receiver   终端1：连接左臂（SDK 4.8），关节阻抗模式，TCP/夹爪工具参数沿用（1.3 kg / 70 mm）。**会让机器人进入受控状态**
             如果有 local/insertion_v2/home/home.json，Home 键回到它记录的关节角；否则回原写死的姿态
  mouse      终端2：3D 鼠标，按住 Menu 才移动；手柄运动事件超过 150 ms 未更新时停止输出非零增量
             默认满偏 20 mm/s、5°/s；实际速度 = 10 × scale，要改可追加 --translation-scale 1.0 --rotation-scale 0.3（即 10 mm/s、3°/s）
  save-home  不动机器人：把当前关节角记为 Home（先用鼠标停在插口前 1–2 cm），重启 receiver 后生效
  show-a     不动机器人：读当前关节角，拍头部双目和腕部各一帧，画 A 轴、区域框和模块外形（品红）
             默认用假设的 A；追加 --contact-frame local/grasps/<名字>/contact_frame.json 用实测 A
             结果在 local/roi/v2_<时间>/，看 *_roi.png
  show-module 不动机器人：按11-10三组核对后的固定参数画三路模块，输出干净RGB裁剪和坐标关系
             仅适用于当前夹持，重新夹持/滑动后需重新测T_E_A；结果在 local/roi/module_<时间>/
  measure-a  不动机器人：双目拍照 → 在校正图上点 head（A：模块最前沿、宽度和插入段高度居中）和 tail（模块后部一点）
             → 写 local/grasps/v2_<时间>/contact_frame.json；可追加 --reference 上一次的 contact_frame.json
  wrist-a    不动机器人、不需要 receiver：拍一张腕部原图 → 在放大图上点模块已知点 → local/grasps/ep_<时间>/contact_frame.json
             每回合插入前用这个标 A（侧向约 0.5–1.5 mm，沿插入方向约 4 mm）；腕部相机不能被 wrist_live 占用，
             录制时追加 --source /omi/wrist/color/jpeg；先验固定为双目关键点 A（可用 A_PRIOR=文件 覆盖）
             检查图 wrist_check.png：橙 = 先验，品红 = 新 A。show-a 追加 --contact-frame 它 可在三路图上复查
  auto-a     不动机器人、不点选：重夹后在 Home 拍一张腕部图，自动对齐模块边缘 → local/grasps/auto_<时间>/contact_frame.json
             以 wrist-a 点过的一次为参考（默认 local/grasps/ep_20261105_151806，可用 A_REF=目录 覆盖）；
             未通过质量检查则不写结果，提示改用 wrist-a。录制时追加 --source /omi/wrist/color/jpeg
  以下三个不动机器人，用模块夹持段上表面的 ArUco 标记（DICT_4X4_50）测 A；默认抓 10 帧平均：
  marker-detect  只看识别：local/insertion_v2/markers/detect_<时间>/detect_zoom.png，打印 id、边长 px、跨帧抖动
  marker-cal     标记贴好后标定一次 T_A_M → local/insertion_v2/markers/module_marker.json，二选一：
                   卡尺：--id 0 --side-mm 12.0 --left-gap-mm 3.1 --right-gap-mm 3.1 --rear-gap-mm 5.0
                         （左右侧面到标记黑框的距离，可各给两个值：标记前端、后端；--front-gap-mm 为模块前沿到标记前边）
                   点选：先 wrist-a 点一次（同一次夹持），再 --id 0 --side-mm 12.0 --contact-frame local/grasps/ep_<时间>/contact_frame.json
                 已有文件要覆盖时加 --overwrite
  head-aim       调头部双目朝向用的实时预览（左眼，中心十字 + ±5°/±10° 俯仰刻度线；q 退出，s 存图）；不动机器人
  marker-a       每次重夹后：标记 → local/grasps/marker_<时间>/contact_frame.json，检查图 wrist_check_zoom.png
show-a / measure-a 需要 receiver 在运行（从 /tj/info/sdk_feedback 读关节角），且腕部相机没有被其他程序占用。
EOF
    exit 0 ;;
  receiver)
    if [[ -f local/insertion_v2/alternate_home/home.json ]]; then
        set -- "alternate_home_file:=$root/local/insertion_v2/alternate_home/home.json" "$@"
    fi
    home_file=local/insertion_v2/home/home.json
    if [[ -f "$home_file" ]]; then
        home="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["q_deg"])' "$home_file")"
        echo "Home 使用 $home_file：$home"
        set -- "home_joints_deg:=$home" "$@"
    else
        echo 'Home 使用原写死姿态（还没有 save-home 记录）'
    fi
    exec bash scripts/test_sdk04_spacepilot.sh receiver "$@" ;;
  mouse)
    echo '插入 v2 鼠标速度：满偏 20 mm/s、5 度/s（下面 test_sdk04 打印的 15 mm/s、3 度/s 是它自己的默认值，已被覆盖）'
    exec bash scripts/test_sdk04_spacepilot.sh mouse --hold-motion --translation-scale 2.0 --rotation-scale 0.5 "$@" ;;
  save-home|show-a|show-module|measure-a|wrist-a|auto-a|marker-detect|marker-cal|marker-a|head-aim) ;;
  *) echo '未知操作，参见 --help' >&2; exit 2 ;;
esac
source scripts/env_ros.sh
# Head stereo was overexposed (2026-11-05: 37 % saturated at exposure 80000); override with later --head-* flags.
head_light='--head-exposure 2500 --head-brightness 0'
# Wrist camera: the 2026-11-05 recalibration (local/vendor/wrist_mono_20261105) is the default now.
# The temporary local/calib/wrist_extrinsic_override.json is kept but no longer applied (it had absorbed A error).
wrist_flag=''
export ROS_DOMAIN_ID=115 ROS_LOCALHOST_ONLY=0 ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
if [[ "$action" == show-module ]]; then
    exec .venv/bin/python -m attention_insertion.tools.three_camera "local/roi/module_$stamp" --live "$@"
fi
if [[ "$action" == save-home ]]; then
    exec .venv/bin/python -m attention_insertion.tools.save_home "$@"
fi
if [[ "$action" == wrist-a ]]; then
    # Fixed prior, not the latest ep_*: chaining let one bad run (ep_20261105_151614, 27 deg off) bias the next.
    # Override with A_PRIOR=<contact_frame.json>.
    prior="${A_PRIOR:-local/grasps/v2_20261105_111118/contact_frame_keypoints.json}"
    echo "先验 A：$prior"
    exec .venv/bin/python -m attention_insertion.annotation.wrist_a measure "local/grasps/ep_$stamp" --prior "$prior" "$@"
fi
if [[ "$action" == auto-a ]]; then
    reference="${A_REF:-local/grasps/ep_20261105_151806}"
    echo "参考：$reference"
    exec .venv/bin/python -m attention_insertion.annotation.wrist_a_auto "local/grasps/auto_$stamp" --reference "$reference" "$@"
fi
if [[ "$action" == head-aim ]]; then
    # system OpenCV (Qt GUI) comes first after env_ros.sh; the venv's is headless
    exec .venv/bin/python -m attention_insertion.tools.head_aim "$@"
fi
if [[ "$action" == marker-detect ]]; then
    exec .venv/bin/python -m attention_insertion.annotation.marker_a detect "local/insertion_v2/markers/detect_$stamp" "$@"
fi
if [[ "$action" == marker-cal ]]; then
    exec .venv/bin/python -m attention_insertion.annotation.marker_a calibrate "$@"
fi
if [[ "$action" == marker-a ]]; then
    exec .venv/bin/python -m attention_insertion.annotation.marker_a measure "local/grasps/marker_$stamp" "$@"
fi
if [[ "$action" == show-a ]]; then
    exec .venv/bin/python -m attention_insertion.tools.show_roi "local/roi/v2_$stamp" --joints topic $head_light $wrist_flag "$@"
fi
exec .venv/bin/python -m attention_insertion.annotation.measure_contact_frame grasp "local/grasps/v2_$stamp" --joints topic $head_light "$@"
