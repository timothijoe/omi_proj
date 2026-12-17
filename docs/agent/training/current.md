# Training 当前摘要

2026-12-10 [偶发安装偏差仿真预设与 RL 准入](../../../../omi_shapeforge/docs/chronicles/2026-12-10-operating-mix-rl-preset.md) 已启用；两批大偏差各从 Flow IL 的 0/16 提升到 16/16，小偏差动作与冻结策略一致。

2026-12-10 [中等安装偏差的难度校准与六组复测](../../../../omi_shapeforge/docs/chronicles/2026-12-10-moderate-mount-factorial.md)：外档设为 ±0.22 mm，Flow IL + PPO 在六组中领先，两批平均成功率 91.7% 和 89.6%。另取 7/8 小偏差、1/8 较大偏差的独立部署档，Flow IL + PPO 为 87.0% / 85.4%，冻结 Flow IL 为 87.5% / 85.9%。

2026-12-10 [五点完整策略的 2×3 混合安装偏差对照](../../../../omi_shapeforge/docs/chronicles/2026-12-10-mixed-mount-factorial.md)：三个训练种子、等预算、两批独立各 64 初态。普通 IL + GRPO 与 Flow IL + PPO 在六组中领先，冻结 Flow IL 两批均为 50%。

2026-12-10 [PPO 与 SAC 六轴终局奖励对照](../../../../omi_shapeforge/docs/chronicles/2026-12-10-pose6-ppo-sac.md)：同一 Flow IL 起点，5,504 步后 PPO 在 ±2° 和 ±5° 各成功 32/32；本次 SAC 各为 0/32。在线训练全程自主。

2026-12-10：[local_v11 局部插入的 Flow IL、Q 引导 RL 与 Flow-GRPO](../../../../omi_shapeforge/docs/agent/simulation/evolution/local-flow-insertion.md) 已完成训练及同初态闭环评测，含两档 GRPO 预算、权重与回放。

2026-11-24：[50段多样化示范与BC验证](../../../../omi_shapeforge/docs/agent/simulation/evolution/diverse-demonstrations.md)完成：BC验证0/10、留出0/8；BC未达到预登记门槛，本轮未启动RL。dataset v2完整保存准备前缀但不模仿其动作，按需读取避免历史窗口常驻内存。


2026-11-23：[新合同BC／反馈RL重训](evolution/isaac-staged-retraining.md)完成：无接管BC 0/2、RL 0/2，接管训练2/3；原生阶段／worker全部退出0，历史143来源仍未确定。

2026-11-23续开发：[Isaac在线规则恢复](../../../../omi_shapeforge/docs/agent/simulation/evolution/online-insertion-recovery.md)已接入训练worker和Gate，正常及±1 mm三例真实RPC检查通过。诊断脚本提供提议，未训练SAC／BC；自主成绩仍为原记录。

2026-11-23：新增无Isaac／ROS依赖的`hil.insertion_task`公共任务判定模块，已用于[分阶段插入脚本验证](../../../../omi_shapeforge/docs/agent/simulation/evolution/staged-insertion-contract.md)。新任务需独立合同和新数据，旧BC／RL成绩不重算；本轮未重训或部署真机。

2026-11-23：[Isaac顺滑通道候选重训](evolution/isaac-smooth-retraining.md)已完成：BC0/4、最终RL0/4无接管成功，含接管训练4/6。BC3000次、Critic1664／Actor768次，1966条新经验，独立恢复核对通过。新增共享干预统计及[实仿对齐清单](evolution/isaac-hil-alignment.md)；本轮没有改善自主表现，未做真机部署。

2026-11-22：[Isaac规则反馈RL链路已运行](evolution/isaac-rule-feedback.md)。BC1000次、Critic224次、Actor96次，独立进程续训和经验池恢复通过；三回合接管下2/3到位，无接管评估0/2。规则来源与真人标签保持区分。

本次完整接续入口：[当前进展与问题交接](../../../../omi_shapeforge/docs/chronicles/2026-11-21-current-progress-handoff.md)。下方带日期的旧任务状态属于各阶段快照，不能替代最新无接管测试结果。

2026-11-21 已完成[10回合BC＋20回合带接管RL对照](evolution/contact-intervention-study.md)。普通BC验证0/2，旋转加权BC验证2/2；两批8个不同测试／确认初态中，加权BC 7/8、第一轮RL 8/8自主成功。等数据额外BC和另一RL组合首批均0/4；保留失败对照，不把接管训练成功算自主成功。样本及初态范围有限，不能保证10＋20普遍成功。旧22次更新阶段的0/2属于历史链路冒烟。

2026-11-21 最新：[新接触资产训练](evolution/contact-simulation.md)。SIM-OM001-OS001-r03已通过模型接触和机械臂规则插入退出；本仓库接入新合同、1746条规则数据、400次pre-tanh BC和混合SAC／续训。视觉策略留出闭环仍0/2，姿态反馈和卡滞恢复待完善；原无接触入口保留。

2026-11-21 新增[规则示范辅助仿真训练](evolution/scripted-simulation-demonstrations.md)：独立 scripted 来源、200次视觉BC、规则／在线各半混合SAC、冻结BC编码器和Critic预热。16段规则轨迹成功，视觉策略留出闭环仍未成功；旧真人路径保持独立。

2026-11-21 新增独立[ShapeForge 仿真训练链路](evolution/shapeforge-simulation.md)：两路真实渲染 RGB＋十帧历史＋其他字段 padding，接现有视觉 SAC／replay／learner；300 条经验、20 次更新，权重回用和独立进程续训验证通过。无接触预插入，策略评估未成功。原真机训练及历史数据不受影响；[命令](../../../tutorials/shapeforge_sim_training.md)。

2026-10-24 23:05:58只读核对：当前实际训练已是新任务`local/rl_training/spacepilot_bc6148_rl_20261024_215949`，初始化记录为BC6148空池、RL从0开始；Actor WAIT_START／已加载6150，Learner TRAINING／更新6472／已发布6450。网页8768指向该新任务。下方45994条、30897权重和剩余70是旧任务清理时快照。主JSON默认run仍指向旧任务，续跑新任务需显式`--run`。见[完整快照、入口与待办](../../oct24_development_checkpoint.md)；本次仅记录，没有启动／停止训练，也未重新审计新任务全部数据。

2026-10-24最新：[外部相机断流审计与清理](chronicles/2026-10-24-external-camera-outage-cleanup.md)。16:32:29后断流，17:07:54仍不可见、17:08:36记录已恢复；latest模式持续沿用旧RGB。用户授权删除已入池的20个回合：已归档校验后从活动目录删除20个完整原始回合、30个派生片段及SQLite的5681条经验，51675→45994（人工12651、策略33343）。另1个原已排除的异常回合保留。Actor/Learner正常停止，最终30897、停止前Actor30200；权重未回滚，仍可能受污染，未自动重启。累计已开始230、剩余70，删除台账防止返还20名额。临时缓存重建及batch64双池抽样通过；断流采集／入池门控尚未修复。下方Oct17–18数字保留为历史。

2026-10-18停止核验：[编年](chronicles/2026-10-18-spacepilot-rl-stopped.md)与[证据](../../evidence/spacepilot_rl_stopped_20261018/README.md)。任务于10月17日23:42正常CLOSED，无强杀；最终actor.pt/learner.pt均4628，停止前实际操控4150。67回合（成功标记43、超时17、普通结束6、断连1），66可训练、13360条全部登记；原run续跑剩余233回合。权重/索引检查通过，未启动恢复训练；不将成功标记视为自主成功率。

2026-10-17最新：[SpacePilot采集→BC6148→在线RL纪传](evolution/spacepilot-bc-online-rl.md)与[当天编年](chronicles/2026-10-17-spacepilot-bc-online-rl.md)已整理。10个新采回合保留9个正常回合/1499样本；CUDA两阶段2000+4000步得到BC6148，训练MSE0.00223588。按用户要求从BC权重新建空池RL，30秒、累计300、视觉/融合冻结、预热后触觉训练，保留旧after-inference、publish50/reload10及预算比例1。参数经--parameter显式加载，夹爪开启、marker暂关。

23:29:17[只读快照](../../evidence/spacepilot_bc_rl_20261017/README.md)：Actor已加载2750、有效完成49；Learner更新3367/已发布3350，触觉训练true、融合false；50个结束审计（成功标记37、超时11、输入断连1、普通结束1），导出9308条。这是运行中证据，不是最终统计或自主成功率。当前命令见[在线教程](../../../tutorials/spacepilot_bc6148_online_rl.md)。新standalone数据的动作范围已经扩展并随BC6148继承，不能与旧范围模型混用。原手柄保持默认兼容。

2026-10-12已[同步纪传体与编年体](chronicles/2026-10-12-documentation-consolidation.md)：
在线RL、缓存、监控三个主题纪传更新到当前基线，补齐weights-only、自动续跑、探索、预算、归档与网页统计。
旧的20秒/batch2/三物理池和早期未验收描述明确标为历史或旧后端范围；本次仅文档。

2026-10-12文档汇总：[当前训练说明](../../current_training_guide.md)、[全量Markdown索引](../../markdown_index.md)
及[常用指令](../../../tutorials/common_live_commands.md#rl-new)已整理。
明确在线RL根据已有run目录自动恢复，区别固定BC评估的resume参数；新建BC空池、原目录续跑、外盘完整恢复及监控分别给出命令。
任意RL checkpoint新建空池仍未实现；本次仅文档，模型/参数/数据未改。再次读取当前任务仍CLOSED，最终checkpoint记录16677。

2026-10-11已停止并[完成外盘归档和buffer恢复验证](chronicles/2026-10-11-external-archive-restore.md)。
`/media/zhoutong/zt-think-d1/legion_data/date_related/oct_11_data/` 保存完整会话、最终16677权重、原BC、代码和教程，
221646个会话文件SHA核验通过，约5.90 GiB；本机原目录保留。索引53513条，另449条末回合已保存待续训补导入。
从外盘实际解包后以1/2 GiB预算重建471条缓存、两池batch64抽样和真实模型CPU推理通过；未启动机器人或训练更新。
新增 `scripts/training_archive.sh` 支持校验/恢复/试装buffer，见[恢复教程](../../../tutorials/oct11_archive_restore.md)。

2026-10-11 20:34：用户确认当前版本可运行，已整理[在线HIL RL可运行基线](chronicles/2026-10-11-runnable-baseline.md)。
代码定位 `oct_10_branch` / `e57bd5e04c6db88c76b5d4ea9842f43badd5359a`；45秒、batch64、原BC初始化、仅新数据、双池缓存与探索已联通。
快照：Actor已加载6950，Learner更新7330；57个已结束回合（成功28、timeout25、人工结束2、异常2），另1个暂存。
文档保存完整续跑命令、数据/模型位置及待办；可运行不等于效果最优，触觉解冻/gamma和现场异常尚待迭代，本次仅记录。

2026-10-11 19:58：[触觉训练与gamma待改记录](chronicles/2026-10-11-tactile-gamma-pending.md)。
用户要求先记录、不修改。3750 checkpoint确认gamma=0.98、共享编码器仍全冻结；触觉解冻列为待实现。
成功+1跨100/300/450步的折扣约0.13262/0.002333/0.000113；本批19个有成功标签回合的有效transition中位数278。
已记录时间/步数/片段口径和后续对照候选；本次仅文档，未调整任何训练参数或权重。

2026-10-11 18:52：[batch64在线训练与探索现场核验](chronicles/2026-10-11-batch64-exploration-live.md)。
用户选择先用64测试、不继续容量对照。45秒空池会话已开始新采集；Learner batch64、更新612，仍在Critic预热；
Actor版本0、SAVING，配置std0.05/clip0.15。实际policy记录有非零噪声及加噪后动作，human记录exploration=null。
已核对六轴动作与噪声差值一致；此为运行快照，尚不代表效果或64/128显存/吞吐对照结论。

2026-10-11 18:43：按用户要求[再次清空并改为45秒](chronicles/2026-10-11-invalid-data-reset.md#第二次清空并改为45秒1843)。
新增4回合/792条与RL1792已归档，4521文件哈希核验。活动路径不变，仍含历史名称30s，实际所有契约已为45秒；
恢复原BC12045、Demo/RL/回合/更新数均0。8771已核对45秒与空池，原启动命令继续有效，未启动机器人。

2026-10-11 18:34：[问题数据已归档并重建空池](chronicles/2026-10-11-invalid-data-reset.md)。
用户指定30秒会话的3回合/714条transition及RL1714整套状态已归档；2985文件SHA一致。
活动路径仍为 `bc12045_newdata_30s_20261011_01`，恢复原BC12045参数、Demo/RL/回合/更新数均0；
原BC文件哈希未变，30秒时限保留，原启动命令可继续使用，未启动机器人。

2026-10-11最新：[30秒新会话与双池/回合可视化](chronicles/2026-10-11-30s-buffer-dashboard.md)。
已准备 `local/rl_training/bc12045_newdata_30s_20261011_01/`，原BC12045张量不变，Demo/RL均空，
所有新契约统一30秒，未替用户启动机器人。监控8771已启动，新增双池驻留/登记存量、内存与回合结果卡片及筛选。
65项回归通过、1跳过，桌面/窄屏浏览器检查通过。启动和后续监控重启命令见记录。

2026-10-11最新要求：[只继承BC权重、全部训练数据新采集](chronicles/2026-10-11-weights-only-new-data.md)。
新增 `prepare_bc_rl.sh --weights-only`，不读取旧Demo/数据索引，Demo/RL均空；Actor启动也不再依赖旧观测。
已准备 `local/rl_training/bc12045_newdata_only_20261011_01/`，BC12045逐张量一致，源索引/记录均0，
真实模型CPU加载检查通过；53项回归通过、1跳过。本次仅准备，未启动机器人。
推荐命令明确 `--min-online 100 --min-demo 100`，须先有本批新人工接管数据，只有策略数据时Learner等待。
此前仅不传recorded-source的命令仍保留旧Demo，已不符合用户本次要求。

2026-10-11探索已接入：[在线策略受限高斯噪声与换权重](chronicles/2026-10-11-online-exploration.md)。
新参数 `--exploration-noise-std 0.05 --exploration-noise-clip 0.15` 只扰动已选中的策略动作，
记录实际动作与噪声审计；默认关闭，重启带参生效，人工/握手不加噪声。相关软件测试已通过，未执行真机探索。
17:53:55会话已正常关闭：Actor最后版本0、1个有效回合，Learner已发布4777。
下次续跑直接加载最新权重；运行中仍每新增10个有效回合检查。前述17:46快照是更早的运行状态。

2026-10-11在线启动：[BC12045新缓存在线会话](chronicles/2026-10-11-cached-online-start.md)
`local/rl_training/bc12045_cached_online_20261011_01/` 已准备并由用户启动，原BC完整初始化，
16/20 GiB缓存、历史录制只读接入、1000步预热、每10个有效回合检查权重、禁用夹爪按键。
17:46:55现场快照：首回合timeout、198条有效transition；Learner更新3976次、已发布3950，
Actor仍为初始版本0等待Start，尚未到换权重间隔。加载无错误；这不是仅准备或离线实验状态。
启动、续跑、监控8768及新回合回放8766的完整命令见该记录；数字为运行中快照，非最终统计。

2026-10-11追加：完成[Critic奖励/Q诊断与延长预热对照](chronicles/2026-10-11-critic-diagnostics.md)。
1000步预热实际正奖励命中3次，4000步仅8次，成功终止目标均精确为+1。
两组最终留出Q均值分别-0.93783/-0.61223，人工动作MSE分别0.18250/0.18650；延长预热没有解决负Q，
未修改生产默认。两组内存峰值均9.442 GiB、来源/编码器不变，Learner已结束、没有部署；91项回归通过、2跳过。
训练已持久记录逐批奖励命中、Q/目标Q、TD误差；下一项对照应关注成功样本的采样覆盖。

2026-10-11：缓存启动门槛已修正，扣除固定示范并为两池留足启动配额；不可能满足的配置直接报错，
验证失败不发布权重。相关回归85通过、2跳过。
首轮有界离线实验完成：16回合训练、3回合留出，BC12045初始化，1000次Critic预热＋200次后续更新，
共100次Actor更新；留出人工动作MSE 0.20858→0.18264（下降12.44%），受管内存峰值约9.44 GiB。
留出双Q均值仍偏负，不能据此声称任务成功率改善；下一轮优先观察成功奖励样本命中与价值估计。
产物在 `local/experiments/cached_rl_exp01_20261011/`，Learner已结束，原BC/数据未变，未运行机器人。
夹爪按用户要求假定闭合，本轮不检查或改变夹爪。见[实验记录](chronicles/2026-10-11-cached-offline-exp01.md)。

2026-10-10最新修正版已补做真实数据复测：复用1387示范＋3579在线的只读来源索引，实际人工记录
验证RL单独淘汰/Demo保留同一数组、两边淘汰后移出缓存、从磁盘恢复到RL且不自动进入Demo。
996组并发混合/Demo采样无中断；4/6 GiB预算下受管峰值约4.034 GiB，CUDA更新4步并恢复续训2步通过。
原始11257文件哈希不变，测试Learner已结束。见[最新真实复测](chronicles/2026-10-10-cached-dual-replay.md#最新修正版真实数据上的独立淘汰与gpu复测)。

2026-10-10缓存双池边界修正：两池滚动后各自提交采样索引，人工数据不会因仍驻留就被自动加回已退休的池。
Demo或RL任一侧仍保留时继续共享该数据，两边都退休后才释放缓存；预算不足不强制挤掉另一侧保留项。
具体问题与测试见[双池验证记录末节](chronicles/2026-10-10-cached-dual-replay.md#随后补充两个池独立淘汰)。

2026-10-10共享缓存双池已实现：新后端 `omi-cached-dual-replay-v1`，全量磁盘索引＋共享完整transition内存区，
初始示范固定保护、人工干预一份数据两组索引、50/50采样、后台自动读取周期回合与滚动换入。
默认合计16 GiB驻留目标、20 GiB受管管线预算（非总进程RSS）；旧会话不自动迁移。
真实数据按4/6 GiB小预算验证：1387初始示范＋3579在线全部登记，1884条驻留，峰值约4.146 GiB；
预取暖缓存batch2 P95约0.0495ms、batch32约18.63ms，CUDA更新和恢复通过，原数据/BC哈希未变。
见[机制](evolution/cached-replay.md)、[验证](chronicles/2026-10-10-cached-dual-replay.md)与[启动教程](../../../tutorials/cached_replay.md)。

2026-10-10离线Learner验证通过：本批19个单帧BC回合重建7308个窗口并逐项核对，
导出3579条transition（人工2273、策略1306）、38个片段，只排除38条握手零动作。
独立验证副本在CUDA完成8次Critic、3次Actor更新及检查点续训/输出一致性验证；原始数据和BC哈希未变。
验证采用online/interventions各256条的小池、2步预热，全量导入但抽样训练，不代表任务效果或正式训练已启动。
产物在 `local/diagnostics/bc12045_learner_validation_20261010_02/`，Learner已结束。
完整范围与指标见[本次验证记录](chronicles/2026-10-10-recorded-bc-learner-validation.md)。

2026-10-10归档完成：当前BC会话12个旧格式回合与此前BC12045异步RL会话4个SDK拒绝回合，
已移至 `/home/zhoutong/Downloads/oct10/old_version_data/`，保留来源目录结构、不留原路径软链接。
2909个文件逐文件SHA-256一致。当前BC目录仅保留19个单帧格式回合、3617条动作；模型和经验池未改。
范围、保留项和恢复定位见[迁移记录](chronicles/2026-10-10-old-and-sdk-episode-archive.md)。

2026-10-10现场交接：用户实际运行固定BC12045（`bc_rollout`），没有Learner，BC快照与来源哈希未变。
整理时已正常关闭，`CLOSED/error=null`。新格式最终19回合、3617条动作（策略1306、人工2273、握手38），
3672个观测节拍，8个按键成功、10个超时、1个提前结束；ready/imported均0，未入RL池。
现场5回合存储检查通过，代表回合观测NPZ缩小约9.20倍。首回合开头9拍因EEF不可用未形成完整观测，
对应视觉/触觉也未独立保存；之后EEF只读探针50Hz、347条全部有效，最新4回合815观测均有EEF。
新订阅等待首条消息3.08秒，但不能据此确定旧缺失根因；完整事实、最终统计与后续边界见
[固定BC现场进展与现象](chronicles/2026-10-10-fixed-bc-storage-live-review.md)。

2026-10-10：periodic async RL 改为回合内单帧共享存储，首个窗口保留十帧，连续后续窗口只新增当前帧。
观测、动作及 ready 片段共用帧文件，读取时精确重建历史和 mask；旧格式兼容，固定容量 replay 布局不变。
真实 182 个观测窗口从157.17 MB降至17.15 MB（约9.17倍），含动作副本共361个窗口逐字节重建一致。
152项回归通过、2项跳过；需正常退出并重启 Actor/Learner 后对新回合生效。
见[当前存储机制](evolution/real-online-rl.md#回合观测的单帧存储2026-10-10)及[验证记录](chronicles/2026-10-10-observation-frame-storage.md)。
代码定位、生效步骤与现场待验证项已整理到[本轮交接](chronicles/2026-10-10-observation-frame-storage.md#本轮交接已完成与后续验证)。

2026-10-09 现场试跑排查：新会话两回合178/9条，均因 `sdk_rejected` 异常结束，187条原始记录保留、训练入池0。
第一回合从37条policy切换为连续141条human，未发现按住RB时Actor又选择policy。
已修复接收端跨topic迟到零停止覆盖新通道的缺陷，并补充SDK目标/反馈/状态诊断，底层拒绝原因仍待定位。
117项回归通过、1跳过，接收端已构建；需要现场重启接收端和Actor后生效。
见[证据与边界](chronicles/2026-10-09-sdk-rejection-and-handoff-audit.md)。

2026-10-09 已独立准备 `local/rl_training/bc12045_obs_after_inference_20261009_01/`：
BC12045 完整 Actor 预加载、1387 条初始示范、在线池为空；离线 CUDA 输出与 BC 一致。
首次 3 回合的可复制命令、按键和监控见[本次试跑操作页](../../../tutorials/bc12045_async_rl_trial.md)。
尚未启动真机；后续续跑此目录会加载其最新 RL 权重。

2026-10-09 仲裁更新：启用 policy 的异步 periodic RL 默认在推理完成后读取 RB/摇杆并仲裁，
`--arbitration-mode after-inference`；人工控制也等待推理完成。原立即接管机制保留为
`--arbitration-mode immediate`。人工采集不变，停止/结束/断连仍及时处理。
模式与模型候选/实际选择动作写入审计，见[仲裁记录](chronicles/2026-10-09-arbitration-modes.md)。

2026-10-09 最新：人工采集与异步 RL 的周期路径改为[观测驱动动作](evolution/real-online-rl.md)。
10 Hz 到点取各路 latest，历史不足保留 mask；推理完成即发送，慢推理仅日志、待处理输入只留最新。
EEF 因果、发送相位和回执时序只诊断，不据此阻塞动作或排除训练数据；新数据写入
`timing_policy=diagnostic_only_v1`，BC 读取同步适配。原始观测节拍与动作分别记录。
新人工采集默认 periodic，旧 receipt 会话自动按原模式恢复。其他控制入口保留、降低维护优先级。
本轮为软件验证，未启动真机；[完整记录](chronicles/2026-10-09-observation-driven-control.md)。

2026-10-09 修复 Start 清空 SAC 十帧输入的问题：等待期间持续积累的滚动观测在
开始回合时保留，仅使上一回合动作候选失效；历史完整且新鲜时无需重新等待约 1 秒。
首次启动帧数不足、缺流或过期时仍受原门控约束。同步与周期入口均已接入，
需重启 Actor／手柄控制程序生效；107项软件测试通过、3项跳过，尚未实机验收。
[实现与证据](chronicles/2026-10-09-start-history-retention.md)
· [操作说明](../../../tutorials/async_rl.md#2026-10-09start-保留十帧输入)。

2026-10-09 新增[Actor/Learner 统一监控网页](evolution/training-monitor.md)：
传感器与模型输入、RB 仲裁、回执/保护只读状态、ready/imported 链路、Learner 与权重版本
同屏查看，并可打开原始回合逐帧审阅。新版异步入口自动写出后台心跳，旧会话明确显示历史快照；
不改变训练预算、动作、入池或策略刷新设置。已有真实会话统计及软件/HTTP验证通过；
浏览器视觉与真机并发性能尚未验收。[启动教程](../../../tutorials/training_monitor.md)。

2026-10-09 存储更新：选定旧 RL 会话、旧人工采集、旧 BC 评估和离线数据已迁往
`/media/zhoutong/zt-think-d1/omi_proj_data/local/`，原路径用软链接兼容。
当前 `rl_live_01`、BC12045、对应 seed/索引、新示范和最新 BC 评估保留本机；
外置旧会话续训前需恢复到 SSD。完整范围和状态见[存储契约](../interfaces/local-storage.md)
与[本次编年](chronicles/2026-10-09-local-data-relocation.md)。

2026-10-09 新增[真机 RL 回合逐帧只读查看器](../../../tutorials/rl_episode_visual_review.md)：
按原始周期浏览外部/腕部相机十帧历史、触觉场、动作来源和训练片段状态；当前会话识别
10 个完整审计回合及 1 个中断暂存目录。该入口不改变入池判定，也不能凭看图证明
EEF 因果时序或策略成功率。实现及检查见[编年记录](chronicles/2026-10-09-rl-episode-visual-review.md)。

2026-10-08 最新：新 BC12045 热启动的真机 RL 已完成首批 10 个完整回合，
8 个回合导出 1059 条有效 transition（约 54.1%）、172 个片段；
在线池 1059、固定初始示范 1387、在线人工干预 548。Learner 在现场完成
6501 次更新；退出时未导入的最后 2 条成功末段已通过**无机器人输出**的
Learner 有界运行补入，现在检查点版本 6502、replay 干净且无待导入片段。
本批真机推理全用版本 650，仍在前 1000 次 Critic 预热范围，
因此训练后 RL Actor 的真机效果**尚未验收**。900 条被排除 tick 中
766 条是命令靠近观测窗口末尾导致的 EEF 因果错位；并非已证实的严重硬件延迟。
全部时间戳、数据质量与使用边界见[首批运行编年](chronicles/2026-10-08-first-online-rl-run.md)
和[真机 RL 纪传体](evolution/real-online-rl.md)。本次未放宽入池规则。

2026-10-07 RL 接入前状态（历史记录）：新 BC12045 已独立建立
`local/rl_training/bc_demo_new_20261007_213643_rl_seed_01`（11 段、1387 条固定示范）
和当时未启动的真机副本 `bc_demo_new_20261007_213643_rl_live_01`。
初始 Actor 与 BC 逐项一致，Critic 新建；离线并发 20 步 Critic 更新和
55 次推理通过，最长 11.52 ms。现场只读传感器检查 8 秒得到 62 次候选，
接收端双路订阅存在、两路检查时均无其他动作发布者，触觉拦截关闭。
**尚未做新模型 RL 真机输出/接管/在线数据导入验收**；BC 的既有 12 次评估审计
没有成功标记，策略效果未证实。启动和观察方式见[异步 RL 教程](../../../tutorials/async_rl.md)。

2026-10-07 最新交接：用户决定**暂缓触觉差值预警与接收端触觉保护**，先整理文档，
下一步再讨论真机 RL。普通固定 BC 周期推理默认不订阅双指 wrench 预警；只有显式
`--wrench-warning` 才启用只读按 Start 取基线监测。独立
`scripts/watch_bc_wrench.sh` 也只在主动运行时工作；最近试看的临时参数为
`ΔFxy=4.0`、`ΔT=1.2`，不是确定的安全阈值。接收端保护最近一次查询为关闭。
RL Actor 没有接入这套 BC wrench 预警；接收端保护默认也关闭，只有在接收端
显式启动 `tactile_guard_enabled:=true` 才会拦截 BC/RL 的模型通道。
当前固定 BC 评估目录有 12 个周期审计（11 个超时、1 个回执链路静默），
没有人工成功标记。完整状态和后续进展见
[新示范、BC推理与RL交接](chronicles/2026-10-07-new-bc-to-rl-handoff.md)。

此前 RL 框架讨论从[新示范、BC推理与RL交接](chronicles/2026-10-07-new-bc-to-rl-handoff.md)
开始：新 BC version12045 已准备固定真机评估，但新双池 RL 尚未建立；旧 RL 双池仍是
早先 BC11795/1296 条示范。周期数据到新 RL 初始种子的准备路径需要独立核对，
不能直接复用当前只懂旧同步回执的 `prepare_bc_rl.sh`。本次核查时 BC 评估已关闭，
目录已有更多到时未标成功的 audit-only 回合；下次启动 RL 前仍须确认无其他动作发布者。

2026-10-07 新采示范 BC 已完成：`demo_new_20261007_213643` 的10个原始回合导出11个
有效人工片段、1387条动作；从旧BC295开始两阶段全量拟合，最佳version12045，
同训练数据归一化动作MSE `0.650336→0.004515`。模型在
`local/rl_training/bc_demo_new_20261007_213643_coarse_fine_01/`，独立评估快照在
`local/bc_episodes/demo_new_20261007_213643_eval_01/`。无独立验证集、无真机成功率结论，
尚未导入旧RL双池。周期格式校验只接入BC读取和BC索引工具，通用校验与RL导入不变。
[训练方法、数据与验证边界](chronicles/2026-10-07-new-periodic-human-bc.md)。

2026-10-07 最新人工采集：`collect_rl_episodes.sh --control-mode periodic --execute` 已由操作者
现场确认 Start→ACTIVE、RB+摇杆非零动作、Back回位和 A/B 夹爪提交。20 秒样例第一回合
200 个周期命令中导出 189 条有效动作，105 次非零动作；到时结束，未标成功。
周期模式独立审计回执与因果观测，英文状态和彩色中文提示并列，显示每回合及本次运行累计条数。
旧进程在保存期间清除了第二次 Start；代码现会将停止后保存期间新按下的 Start 排队到下一回合，
相关软件测试通过，重启后的现场多回合复验仍待完成。纯零动作也可能 `training_ready=true`，
正式用于训练前须检查实际动作和标签。[当前用法与证据](chronicles/2026-10-07-human-periodic-collection.md)
· [采集教程](../../../tutorials/rl_episode_collection.md)。
下面早期“入口仍走同步 receipt”“短按尚未修复”属于历史阶段，不代表此周期采集入口的现状。

2026-10-07本轮交接：双池开发及离线验证已完成；用户决定重新采集人工示范，再训练新BC并启动RL。
新数据尚未用于BC训练或导入现有双池；当前BC11795/双池version8仍基于此前8回合。
最近`demo_new_20261007_203257`共3回合：2段接收端拒绝而discarded，1段64条manual_stop保留。
包络限制仅为待确认猜测，按用户要求暂缓排查，未修改保护；保留数据也尚未完成运动质量审核。
完整交接见[双池记录末节](chronicles/2026-10-07-dual-replay.md#本轮交接重新采集示范再启动bcrl)，
采集操作见[教程](../../../tutorials/rl_episode_collection.md#新一批示范采集2026-10-07)。

2026-10-07最新：独立示范/在线双池已实现，初始人工示范固定保留，在线人工干预双写，
正常RL严格50/50采样，BC约束仅采demo；旧单池兼容但不自动迁移。
新运行目录`local/rl_training/bc_protected_dual_20261007_01`：1296条固定示范，online=0，干预=0。
GPU离线probe追加4步demo-only预热，版本4→8，推理p95=11.03ms；没有真机动作。
相关回归84通过、2跳过；RL version8全部Actor张量与BC11795逐项相等。
预热1000步后若online不足默认100条有效transition则等待采集；不再把历史示范计入online门槛。
[双池开发记录](chronicles/2026-10-07-dual-replay.md) · [运行及迁移教程](../../../tutorials/async_rl.md)。
以下旧目录的单池计数与“尚未固定保留示范”属于之前阶段。

模型选择与冻结范围已核对：[完整说明及最新RL开发记录](chronicles/2026-10-07-bc-protected-rl-and-encoder.md)。
旧BC295加载验证动作MSE最佳的第5轮权重，不是最后第13轮；新BC11795按全部8回合训练MSE选择。
两次BC均只冻结下载的视觉骨干，触觉、视觉历史输入/投影、融合层一直可训练，没有新增解冻。
历史输入层由预训练卷积初始化但独立更新；下载骨干与新BC的38个张量逐项一致。
BC→新RL才冻结整个Encoder，1000步后也不会自动解冻；低学习率部分解冻目前仅是后续建议。

2026-10-07最新：已实现BC保护式RL热启动及periodic→后台校验→ready→replay链路。
独立目录`local/rl_training/bc_protected_20261007_01`继承最新BC11795全部Actor/编码器/归一化，
导入8回合1296条；新Critic/target/优化器，冻结共享编码器，前1000步只更新Critic头，
之后Actor lr=1e-5、human标签BC约束权重10，保存固定BC参考及漂移指标。
新会话标记`periodic_training_v1`启用非阻塞周期控制，旧BC审计入口与旧RL会话不改变。
GPU并发离线验证4步预热，44次推理p95=9.62ms、max=12.65ms，机器人发布者0；
真实BC CUDA单测另外验证预热输出逐项不变、预热后BC约束更新有效且编码器不变（不修改会话模型）。
相关回归58通过、2跳过；CUDA保护测试另行通过。发布的RL version4全部Actor权重与BC11795逐项相等。
这不是现场延迟或成功率验收。运行方式和限制见[异步教程](../../../tutorials/async_rl.md#bc保护式rl热启动最新)。
以下“尚未实现热启动/periodic入池”描述属于之前阶段。

2026-10-07最新（覆盖下文早期BC控制/记录说明）：已完成periodic BC控制、成功动作label replay、
单回合过拟合与全8回合两阶段BC拟合。最新评估目录`local/bc_episodes/all8_coarse_fine_eval_01`，
version11795，8回合1296样本全部用于训练，MSE=0.00088644，无独立验证集。
原version295及单回合version3295保留；用户反馈单回合模型运动与此前有区别，未有成功率结论。
BC默认periodic按100ms目标发送，回执/观测审计异步保存到`periodic_episodes/`，training_ready=false，
BC审计尚不自动入RL池；旧同步记录为`--control-mode receipt`。新保护式RL的periodic路径见上文。
历史动作回放必须使用`replay_success_episode.sh`，BC脚本不是label replay。
完整[开发记录](chronicles/2026-10-07-periodic-replay-bc-fitting.md)与[现场测试教程](../../../tutorials/bc_replay_testing.md)。

2026-10-07补充：异步 RL 入口已接通 Back（314）回 home 与 A/B（304/305）夹爪控制，
修复传输层漏传控制对象、home 路由参数未转发，并补齐本机 CUDA 环境夹爪 SDK 依赖。
Back 仅回合外有效，A/B 回合内外有效；修改后需结束旧进程并重启。
67项相关软件测试通过，尚未验证真机运动。见[修复日志](chronicles/2026-10-07-async-gamepad-home-gripper-fix.md)
及[现场教程](../../../tutorials/async_rl.md)。

2026-10-07最新可运行里程碑：`scripts/run_bc_episodes.sh`固定BC自主执行+RB接管+回合落盘。
准备目录`local/bc_episodes/bc_ready_20261007_01`，恢复运行用`--resume --execute`；
GPU模型校验通过，版本295（BC第5轮）；没有启动机器人、没有Learner子进程。
独立模型快照/哈希防混用；不随10回合更换权重。20秒回合、315/308/307，后台推理与动作检查复用。
这只是BC_EVAL，Critic预训练及RL+BC更新尚未实现，不应声称完整BC热启动RL已完成。
运行方法见[异步教程的固定BC入口](../../../tutorials/async_rl.md)。

2026-10-07最新：新增HIL同结构的确定性BC入口`scripts/train_hil_bc.sh`。
仅原8个人工回合，6段944训练/2段352验证；不将自主动作当示范、不覆盖现有RL目录。
产物`local/rl_training/bc_20261007_20s_01/actor.pt`，验证最佳第5轮，13轮早停。
训练/验证动作MSE=0.03382/0.07961，均值基线验证MSE=0.10422；移动dx符号一致率86.57%。
仍有零旋转示范上的非零预测，尚未真机验证；仅BC Actor，没有已训练Critic或校准探索方差。
不能直接替换现有SAC checkpoint，后续需要纯BC评估或明确设计的RL热启动流程。详见异步教程BC段。

2026-10-07最新补充：异步RL的Actor内部新增专用推理线程，`--enable-policy`自动启用。
回执等待期间预计算最新观测，只执行与当前输入严格配对的候选；交付观测年龄<50ms，
发送100ms检查、回执确认和训练相邻观测连续性保留。RB/重置使旧候选失效，退出回收线程。
实传感器无动作测试：模拟125ms回执延迟，167次交接无超100ms，年龄最大49.28ms。
尚未真机执行或与Learner同时现场验收；现有启动命令不变，详情见异步教程。

2026-10-07最新：以 `test_20261007_161750` 的8个有效回合初始化新的20秒异步RL会话。
6段944条训练、2段352条验证，两段discarded排除；无wrench输入，replay容量4000。
`local/rl_training/seed_20261007_20s_01` 完成100步CUDA更新，重载误差0；
`local/rl_training/async_20261007_20s_01` 并发probe再更新20步，当前版本120。
55次已录观测推理p95=10.76ms、max=11.88ms，机器人发布者0；未启动真机。
100步后验证集315/352条dx为负，不能认为策略学会插接；默认先人工采集+后台训练。
现场命令见[异步教程最新20秒配置](../../../tutorials/async_rl.md)。旧15秒目录仍保留，不混用契约。

2026-10-07后续：用户改为异步Actor/Learner；新增 `scripts/run_async_rl.sh`。
Learner达到数据门槛后持续训练，Actor不等训练；每10个完整有效回合加载最新有效权重（不是best）。
支持独立seed复制、并发离线probe、每步策略版本审计、受监督子进程退出；未启动真机运动。
一条命令自动启动Actor/手柄采集和独立Learner子进程；外部传感器与接收端仍需提前运行。
Ctrl+C关闭本次采集/手柄读取/训练，等待保存后退出；不关闭外部设备服务。默认人工，模型需`--enable-policy`。
已准备 `local/rl_training/async_20261007_01`；开发验证时版本22，106项测试通过、1跳过；
GPU并发probe推理p95约10.5ms，未验证真机ROS端到端延迟或策略成功率。
[最新教程](../../../tutorials/async_rl.md) · [开发记录](chronicles/2026-10-07-async-rl.md)。

2026-10-07：新增按回合交替 RL 最小入口 `scripts/run_alternating_rl.sh`。
完整回合保存后独立进程训练固定步数、核对版本并重载，再等315；默认人工，显式 `--enable-policy` 才启用模型。
训练/保存期间RB人工复位；异常任务暂停且拒绝自动恢复。修复RL结束键短按丢失。
尚未真机联调，不代表策略效果或统一动作物理标定验收。
[运行教程](../../../tutorials/alternating_rl.md) · [本次开发记录](chronicles/2026-10-07-alternating-rl.md)。

2026-10-07：`run_no_wrench_policy_record.sh` 与带wrench推理脚本现默认支持按住RB手柄接管、
单按键码314回home。回位期间模型候选被暂停，松开314后才等待新候选；
真机回位尚未验收。用法见[当前推理教程](../../../tutorials/no_wrench_policy_record.md)，
仲裁实现与测试证据见[手柄记录](../hardware/evolution/gamepad-control.md#2026-10-07推理期间-rb-接管与单按314回位)。

此前网络阶段归档：[2026-10-07：共享编码器、HIL-SERL对齐与中断恢复](chronicles/2026-10-07-shared-serl-resume.md)。
包含实现范围、代码定位、版本兼容、测试证据和后续待办；给后续agent交接可先读此文。

2026-10-07：RL升级为`omi-hil-sac-shared-serl-v2`，保留当前输入（离线wrench关闭），
Actor/Critic真正共享编码器，Critic独占融合编码器梯度；官方式256×256头、LN/tanh、Xavier、
std[1e-5,5]、softplus温度、随机裁剪增强；默认batch256（可显式32）。
仍是PyTorch多模态适配，不是官方数值等价复现；输入融合/actor proprio梯度、限幅、奖励语义等差异明确保留。
旧BC头/加载兼容保持，旧v1 Learner不能直接resume到v2。没有运行新策略控制真机。
采集增加`--resume`按回合边界续写，staging孤立回合排除训练；离线支持多个`--source`目录。
训练SIGINT/SIGTERM延迟至完整更新后保存，周期checkpoint保留；dirty replay不自动恢复。
72项相关测试通过、2项CUDA跳过；含真实已采观测CPU更新/恢复及更新中中断测试。
操作与边界：[采集教程](../../../tutorials/rl_episode_collection.md)、[架构对齐](../../../tutorials/hil_actor_learner.md)。
以下2026-10-06训练结果属于v1，不代表v2已经完成正式训练或效果验证。

2026-10-06新增离线RL实际训练闭环：用户授权暂按现有标签有效，最新采集10段按回合划分
8段929条训练、2段222条留出；真实多模态SAC在GPU完成100次更新并保存重载，随后恢复续训2次至102。
入口`scripts/train_rl_offline.sh`，产物`local/rl_training/offline_20261006_v1/`；
操作及数值见[采集教程的离线训练部分](../../../tutorials/rl_episode_collection.md#2026-10-06离线sac训练流程已跑通)。
磁盘池两流各929（同组人工数据，不是独立倍增），Actor参数变化、冻结参数不变，重载误差0。
原始数据未变，不加载BC头、不发布机器人动作；按键缺陷未修复。
留出动作MSE没有改善、222条最终dx均为负，不能视为策略学会插入，禁止将流程验证误作部署验收。
下面“未训练/未入池”为此前阶段；此次新建了独立训练目录，未修改原session的ready/imported状态。

2026-10-06阶段归档：[RL回合采集、异步写盘与首批数据检查](chronicles/2026-10-06-rl-episode-collection-audit.md)。
用户已采3个session、16段1723条，全部通过只读结构/动作回执/观测连续性校验，未实际入池或训练。
最新10段1151条：2成功、6超时、2提前结束；成功是否真实仍待用户确认，约56%零动作、旋转全零。
已复现307/308短按被最终状态覆盖的缺陷，尚未修复；最早两段超时标签需隔离核实。
BC对新ready回合的加载适配仍待补；当前文件保存成功不等于训练语义全部合格。
以下为按时间积累的阶段记录；冲突时以上述最新归档及教程为准。

最新临时设置：collect_rl_episodes入口强制review=auto，成功/超时/307提前结束的有效回合自动保留；
304/305不参与当前采集流程，无需审核。后台保存完成后仍等315开始下一轮。
数据异常/写盘失败不进入训练池；下文人工审核描述为此前实现，能力仍保留在底层。

最新用户指定默认按键：315开始、308成功结束、307不成功结束（截断）；304保留、305丢弃、311 RB不变。
307与丢弃审核已分离，以下旧305终止描述为历史行为。按键配置属于回合契约，新采集使用新目录。

人工RL采集入口现已改为独立线程压缩/写盘/fsync，主线程只复制快照并提交32条有界队列。
结束后人工304保留/305丢弃，未审核与未写完前不允许开始下一轮、不发布ready。
运行中305改为手动终止（截断），不会直接丢弃；异常/队列满仍排除训练。
审核与后台排空期间继续处理RB复位。此改动仅接入collect_rl_episodes新入口，
旧hil.actor及旧demo采集仍用同步EpisodeSpool/各自存储，不声称全部在线训练入口已迁移。
下文自动保存描述为此前阶段，当前以人工审核教程为准。

新增[人工RL回合采集入口](../../../tutorials/rl_episode_collection.md)：不依赖模型/learner，
开始按钮→成功或15秒超时→零动作停止、自动保存→RB人工复位→再次开始。
成功/有效超时均保留完整transition，复位不入池，异常段排除；Ctrl+C保留审计前缀。
新入口走实际手动话题，新增带ID的manual回执，执行前检查接收端协议和手柄。
旧接收端不支持时拒绝启动；没有替换现场进程或实机验收。物理复位仍由人工完成。
在线Actor另补回合外手柄复位和命令间成功停止；尚未统一其全部人工路由/模型迁移流程。

最新阶段已归档：[现场后退诊断与无wrench对照](chronicles/2026-10-05-policy-input-audit-no-wrench.md) →
[当前运行/录制教程](../../../tutorials/no_wrench_policy_record.md)。用户已试运行带wrench模型，现场观测225窗口完整保存，
离线逐窗复现后退；wrench基线差异明显。已重训无wrench第1000步模型（341训练/161验证），
同一215完整现场窗口仍全负X，幅度有所减小，**方向问题未解决、无闭环成功率**。
新独立入口`run_no_wrench_policy_record.sh`默认训练最佳`actor_train_best.pt`，不改变旧脚本默认模型。
下文“未执行真机”等为当时助手开发验证边界；用户后续现场实验以上述最新记录为准。

时间检查说明：手柄策略wrapper的RGB 500ms分别约束入口header年龄和采样时本机接收年龄，底层默认仍为250ms。源时钟尚未确认；外部RGB专用接收时间策略仅讨论、未实施，两种年龄差大不直接判定无延迟。见[时间基准纪传体](../hardware/evolution/sensor-time-alignment.md)。

实时入口更新：外部RGB默认500ms（`--rgb-max-age-ms`可调，其他输入不放宽）；
执行时`--manual-topic auto`读取接收端manual_delta_topic并核对真实订阅，兼容现场
`/omi/controller_test/decision`。手柄轴/RB/设备与接收端检查失败则不启动发布进程。
本次仅软件与隔离环境验证，未操作真机。

最新实时入口：[wrench BC＋RB手柄仲裁](../../../tutorials/wrench_policy_gamepad.md)，
`bash scripts/run_wrench_policy_gamepad.sh --output <新目录>`默认预览，显式`--execute`发布。
用户要求默认policy-scale=1.0，保留5mm/s、5°/s范数限幅；接收端须订阅两个独立模型/手动话题。
双侧完整wrench历史门控、旧候选丢弃与RB优先回归已覆盖；真实包146样本观测逐字段一致、
CUDA检查点推理一致。未执行真机运动，输入门控不等于峰值保护（后者仍默认关闭）。

2026-10-05最新：[日期bag含wrench的BC训练已完成1000步](../../../tutorials/passive_bag_bc_wrench.md)，
见[本次编年](chronicles/2026-10-05-passive-bc-wrench.md)。四包生成1005条有效样本，
前三包844条训练，最后一包161条验证；第三包503条BC配对取代预览专用335条的训练限制。
模型保留双相机/三场触觉/EEF十帧结构，新增双指wrench[10,2,6]和mask进入MLP融合，
训练集独立归一化。数据在`local/passive_bc_20261005_wrench`，CUDA训练在同名前缀
`_train_v1`目录，1000步/batch32/lr0.0003；进度/完整结果见progress/history/report JSON。
监督是记录指令，不是执行回执；自动返回和成功标注仍未确认，不当作RL transition或成功率证据。

当前现场采用**独立gamepad遥操作＋纯录包**。先看[操作教程](../../../tutorials/demo_bag_dataset.md)、[当前数据契约](evolution/demo-collection-bc.md)和[四包检查记录](chronicles/2026-10-05-passive-demo-audit.md)。以下较早条目保留阶段历史，以此处入口为准。

- `record_demo_bag.sh` 不读取手柄、不发布控制；默认明确topic列表，包含 `/omi/controller_test/decision` 与双指wrench，Ctrl+C或duration停止，不用execute/episodes。
- 用户四包已检查：17.42/22.78/52.48/22.32秒，原始观测和指令完整，使用控制端消息定义后全部解码通过；少量时效异常需清洗。
- 原第三包335条strict观测/实际wire配对预览仍为review-only，240条非零；其16.9秒跳跃不能当连续轨迹。新增BC转换独立生成503条因果观测/指令样本；无ID/回执、成功或返回段标注的限制仍保留。
- 查看器左列双相机/动作/时间，右列最上方六维力/力矩和曲线，下方三场触觉；四位小数、←/→切帧并暂停、历史槽和next observation切换、PNG导出。入口 `local/four-demo-audit-20261005/preview-204949/`，示例 `http://127.0.0.1:8767/?step=242`（需启动服务）。
- 三场触觉使用10Hz十帧，当前＋过去9帧；本次BC recipe已将wrench历史正式接入网络，旧recipe保持原输入兼容。旧在线观测入口尚未提供此新checkpoint的wrench历史。
- 先前10秒只读测试生成70条真实观测/全零占位预览，RGB header age中位约490ms，strict完整窗口0，只用于诊断。它与本次四包真实指令数据区分。
- 集成collector及其快照转换/BC仍作为另一入口保留，软件和合成训练闭环通过。当前独立gamepad包没有其sample/event消息，不能直接使用快照转换器；新增 `passive_preview` 提供真实wire审阅格式。

2026-10-05进展已归档：[HIL环境、SAC与Actor/Learner当前专题](evolution/hil-actor-learner.md) → [操作教程](../../../tutorials/hil_actor_learner.md)。
三项软件实现完成，当前处于真机联调前阶段。下一步依次验证现场观测、按钮/计时、动作回执、短回合入池及learner更新；尚无真实插入成功率或收敛结果。

2026-10-05新增[六维真机HIL环境、SAC与Actor/Learner](../../../tutorials/hil_actor_learner.md)。
ROS reset/step、开始后15秒计时、人工成功/整段入池审核、无夹爪Actor/双Critic/目标网络、
两进程磁盘交接与权重发布已实现。复用冻结ResNet-10＋视觉触觉EEF十帧结构；
默认ROS只读，尚未启动真机训练。42项软件测试通过（含真实多模态梯度与独立进程闭环）；
CUDA专项3项及接收端/保护48项通过；另有既有消息schema测试环境问题。后文“真机组装/learner未接”是早期阶段记录。

2026-10-05新增[完整transition磁盘导入与在线分流API](../../../tutorials/transition_replay.md)。
复用DiskHILReplayBuffer，指定目录、逐行JSONL、契约检查、episode/时间落盘；
成功离线human只进Demo，在线policy进RL，在线human进两流。相关26项测试通过。
当前BC代理标签不能直接当执行命令导入；真机配对、reward/episode及learner仍未接。

2026-10-05新增接收端源码证据：[控制端迁移与审计](../hardware/evolution/robot-controller.md)。原端将ABC各分量除20再重复IK，且从上次命令目标继续，与反馈锚点代理标签不同；此前单次SDK数学审计不能覆盖整条执行链。当前限幅与模型保持不变。

2026-10-05待解决：用户指出当前动作限幅仍有不足，orientation与rotation尚未完全统一，需进一步核对其具体含义、表示转换及限幅衔接。仅记录，未修改控制代码；见[动作缩放策略](evolution/policy-action-scaling.md)。

动作缩放讨论已归档：[分别限幅与统一缩放](evolution/policy-action-scaling.md)。为保留policy平移/旋转比例，建议共用缩放系数；目前仅讨论和记录，代码仍为分别限幅。

最新动作处理：policy先乘policy_scale，再对平移和旋转向量分别保方向等比例限幅到执行上限（默认1mm/1°每步），不再因执行超限直接拒绝。未缩放实验异常边界、输入时效、完整历史和RB优先仍保留。99项相关测试通过，本次未启动真机；详见[policy教程](../../../tutorials/policy_gamepad.md)。

最新：[实时 policy＋RB 接管＋SDK 转换](chronicles/2026-10-04-policy-gamepad-integration.md)已接通。用户确认左臂/FRAME_BASE=0；30秒GPU预览280次推理，234条候选被仲裁选择，未发真机动作。90项测试与1525条GT数学核对通过；EEF临时补偿可显式用于输入，现场TCP及安装方向仍未完成运动标定。下文“未接入”“EEF阻塞”和旋转向量实机接口均为早期状态。

手柄输出 wrapper 已支持显式 `--output-convention sdk-x-forward-z-left`：按假设安装方向 `(x,y,z)→(x,-z,y)` 并将旋转向量转 SDK ABC；默认 legacy 不转换。终端现同时显示原始值、转换状态和最终值，67项相关测试通过。接收端 FRAME_BASE/UserFrame 与实际安装方向仍待核对，用户曾报告旧映射左推导致上下移动，尚未完成换轴后的现场验收。详见[手柄教程](../../../tutorials/gamepad_control.md)。

新增[独立手柄动作选择节点](../hardware/chronicles/2026-10-04-gamepad-intervention.md)：六维映射、RB 按住接管、带时间戳的策略候选选择已实现。现有 `stack_shadow` 仍只读，尚无候选发布者接入；真人干预的真机 transition、经验池和在线训练闭环尚未实现。相关测试 37 通过、1 跳过，实际机械臂动作尚未验证。下文早期“ROS 人工接管尚未实现”记录应结合本次阶段更新阅读。

新增[无关节模型实时影子入口](chronicles/2026-10-04-stack-live-shadow.md)：`run_stack_shadow.sh`读取现场双相机/双指三场/EEF，CUDA计算，仅写本地文件，无动作发布者。19项测试及GPU离线一致性通过；现场strict30秒受EEF时间戳影响，随后诊断30+60秒EEF发布中断，实际推理0次。**实时输入尚未跑通，待EEF恢复及时间问题排查**；末端几何对齐遗留保留。见[操作教程](../../../tutorials/stack_shadow.md)。

新增[不使用关节反馈的GPU历史拼接模型](evolution/nojoint-stack.md)：2000步完成，best1300步验证0.790943mm/0.00321688rad；joint_enabled/mask固定0，末端位姿保留。相对原模型平移高2.48%、旋转低0.44%；单seed、CPU/GPU条件不同。后续影子接入进展见上文，未接执行器。


新增CUDA离线测速：独立`local/cuda-env`，同版本PyTorch2.14.0下当前拼接模型CPU平均27.74ms、CUDA平均7.22ms/P95 9.15ms，约3.84倍加速。FP32、包含输入输出传输、CPU/GPU数值核对通过；未接入在线。见[实验记录](evolution/current-stack-history.md#2026-10-04-cuda-推理对照)。

新增[六关键点候选与人工审核工具](evolution/six-keypoint-review.md)：12图已导入，29个几何候选；真实目标身份尚未确认，0/72命名建议、无人工真值。22项测试和浏览器交互回归通过，不修改policy或启动训练。

新增[当前帧独立＋过去9帧通道拼接、去掉GRU](evolution/current-stack-history.md)：
同划分完成2000步，最佳700步验证0.771823mm/0.00323121rad、归一化MSE0.790969。
较ResNet＋GRU最佳分别降低8.37%/2.07%，单种子结果改善，后期仍过拟合。
当前视觉骨干冻结，历史27通道首层可训练；触觉和状态保留10帧，尚未接入在线节点。
正式产物`local/eef_history/oct04_current9stack_run2/`。
同场2线程CPU推理平均27.34ms、P95 29.12ms；原ResNet＋GRU缓存路径10.00ms，
因此此次验证性能改善伴随在线计算开销增加，详见实验说明。

新增[冻结ResNet-10＋GRU实验](evolution/resnet10-history.md)：官方ImageNet权重已下载并转换核验，
原004/008验证划分重训2000步，最佳100步0.842298mm/0.00329936rad、归一化MSE0.874630。
相对旧CNN最佳误差下降约0.49%/2.41%，单seed小幅改善，后期仍过拟合；未加入定位辅助训练或在线接入。
产物`local/eef_history/oct04_resnet10_run1/`，操作见[教程](../../../tutorials/resnet10_history.md)。

后续硬件动作接口以用户已实机测试的 `axis_test.py` 为参考：10 Hz、六维增量、mm/度。现有策略为m/rad；**用户指定暂按基坐标系旋转向量对接（假设，尚未核实接收端）**。单位换算、跨基坐标系变换及TCP区别已单独注明；增量累加语义仍待核实，尚未启用控制桥接；见[对齐方案](evolution/axis-controller-interface.md)。

新增[在线历史 policy 与可选 wrench](evolution/history-online-policy.md)：10 Hz 因果窗口、reset、缺帧 mask 和 Float64MultiArray 影子候选；wrench12 + enabled2 + mask2，无效或禁用严格置零。旧 v3 权重可禁用 wrench 在线推理，v4 完整观测历史池与训练输入已实现，尚未重训。见[教程](../../../tutorials/eef_history_online.md)。

当前数据、历史模型设计、基线定义及200/2000步训练降幅见[实验与设计总结](evolution/oct_03-experiment-design-summary.md)。

用户说明bag_002包含很多尝试，现移入训练，验证改为bag_004/008（1283训练/242验证）。
单帧和历史模型均从头重训2000步；最佳历史200步验证0.846mm/0.003381rad，
平移优于零动作约16%，旋转接近基线；继续训练仍过拟合，尚不能证明恢复策略泛化。
当前产物`local/eef_history/oct03_split2/`，见[新划分编年](chronicles/2026-10-03-validation-resplit.md)
及[oct_03日志](evolution/oct_03-training-log.md#第三轮用户说明bag_002包含反复尝试调整验证划分)。

此前旧划分已完成最近1秒历史＋GRU的2000步训练，保留原8/2包划分与1525样本。
最终验证1.011mm/0.004215rad；最佳100步0.907mm/0.003405rad，仍仅接近简单基线。
验证曲线显示后续过拟合，屏蔽历史反而改善，尚未证明学到受阻退回。
两轮集中维护于[oct_03训练日志](evolution/oct_03-training-log.md)，
完整验证与产物见[历史GRU编年](chronicles/2026-10-03-history-gru-training.md)。

oct3正式10包已审计并导出1525样本，用户确认后完成首轮2000步训练。
1135训练/390验证；验证平移1.037mm、旋转0.004172rad，均未优于零动作/均值动作基线。
模型、训练曲线与分包预测已保存，检查点重载一致；见[首轮结果](chronicles/2026-10-03-formal-training-run1.md)。
新增离线v3小矩阵/腕部ROI输入：state14，排除无消息wrench，按录包接收时间对齐并保留原header。
跨设备时钟偏移、旧相机帧及bag_009间断见[本轮记录](chronicles/2026-10-03-formal-dataset.md)，
操作见[教程](../../../tutorials/oct3_formal_dataset.md)。

新增[动作 rosbag 与模拟控制端联调](../../../tutorials/eef_action_bag.md)：
Float64MultiArray六维增量，XYZ各5cm、三轴各10°、逆序返回，240帧实收与目标比对通过。
目前验证到模拟目标位姿，未接真实末端控制器；见[联调记录](chronicles/2026-10-03-action-bag.md)。

末端策略已新增[可选腕部输入](evolution/eef-action-space.md#v2可选腕部相机与输入源标记)：
两路RGB各3×128×128，camera_mask为2维，off/required/optional写入版本契约。
bag_004双相机、关闭和optional缺腕部三种场景各两轮140条影子候选通过；
全量流回放曾超时，当前v2使用原始选中帧验证输入链路，不代表全量吞吐验收。

新增[左臂末端动作空间](evolution/eef-action-space.md)：6D基座系增量、未来状态变化代理标签、
独立版本BC与类型化ROS候选。bag_004导出69样本，500步单段拟合，两轮140条影子候选验证通过。
旧七关节BC兼容；未实现人工接管选择、真实控制或独立泛化验证。

已补充[原版 HIL-SERL 接管与经验记录](evolution/hil-serl-reference.md#人工接管动作记录与训练采样)，
并记录[ROS 类型化动作与统一选择方向](../../design/bag-bc-shadow-policy.md#人工接管与类型化动作接口待实现)。
旧关节BC影子预测仍为String JSON；新EEF实验已有类型化策略候选，ROS人工接管链路尚未实现。

新增[录包BC与ROS影子推理](evolution/bag-bc-shadow.md)：真实导出108个样本，500步CPU训练，
同段RMSE降至0.001781 rad；两轮ROS回放218次预测且输入精确一致。
这是单段过拟合/消息链路验证，无独立成功示教验证，不证明插孔能力。
动作绝对弧度语义待确认，只输出shadow预测，不使用腕部/夹爪/TCP。
入口 `scripts/bag_bc.sh`，见[教程](../../../tutorials/bag_bc_shadow.md)。

已增加 [磁盘经验池](evolution/disk-replay.md)，使用 memmap、后台 batch 预取、双流 ring 和干净检查点恢复，训练通过 `--replay-backend disk` 选择。40 项自动测试通过；A 臂 200 步完成 SAC/BC 更新与容量覆盖，短跑不证明策略收敛。图像字段通过合成数据验证，视觉任务、超内存冷盘性能及真机尚未验证。

原版任务及 USB 的动作、奖励/超时、SpaceMouse、观测 shape、RTX 4090、Buffer 与视觉网络核查见 [HIL-SERL 参考](evolution/hil-serl-reference.md)。USB 环境和视觉策略尚未接入 OMI。原版两个池填满的图像数组约 98.3 GB，是源码估算；在线网络约 9.38M、奖励分类器约 6.09M，骨干冻结、投影和控制头可训练，融合特征 832 维。最新补录见 [USB 资源与网络记录](chronicles/2026-10-02-usb-resources-and-network.md)，原始融合维度勘误见 [首次记录](chronicles/2026-10-02-hil-serl-reference.md)。

目前使用单进程 SB3 SAC、可选示范 BC、在线/示范双流回放和 JSONL 录制。训练中的干预来自脚本教师，覆盖整步七维动作后经过共同限位入口；真人键盘覆盖用于已有策略的逐步运行与录制，尚未接入在线训练。训练奖励为 TCP 距离进度、每步惩罚和成功奖励；独立评估使用稀疏奖励。经验池保存最终命令动作，默认每批在线/示范各半。

最新机制、参数和限制见 [HIL 训练纪传体](evolution/hil-training.md)。本机环境最近的 1500 步低熵纯 SAC 复验完成 1400 次 SAC 更新、0 次 BC 更新，固定评估 0/10 → 10/10，独立 30 回合为 30/30；仍使用脚本示范和接管。26 项测试已在配置本地 A 臂场景的环境通过。历史默认熵纯 SAC 失败对照见 [四项审计](../../hil_rl_reproduction.md)。真人连续干预、真机反馈与 LeRobot 分布式 actor/learner 尚未接入。

形成过程见 [首期编年](chronicles/2026-10-01-hil-sim-training.md)、[双流审计](chronicles/2026-10-01-policy-improvement-audit.md)、[低熵实验](chronicles/2026-10-01-low-entropy-sac.md)、[本地环境复验](../simulation/chronicles/2026-10-01-omi-environment.md)和[实现文档核查](chronicles/2026-10-01-training-implementation-docs.md)。
