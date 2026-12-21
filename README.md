# async-agent-rl · WebShop 多轮购物与在线 GRPO

**训练引擎**　[固定批次对照和 FSDP2 验证](reports/training.md)包含使用实际提示和采样 logprob 的全参数梯度检查。第 12 步模型的三个批次均已重放。正式训练可追加 `--budget 3072 --activation-gib 8`，保留原来的分组并按形状选择重计算层数。默认依旧采用原训练路径。

## 共享机器的训练对照

以下命令在项目根目录使用 if 环境执行。两个实验串行运行。每个实验检测两张卡都无计算进程且各有 44,000 MiB 空闲后启动，运行期间定期核对本项目进程树。若出现其他作业，则写入 YIELD 标记，请本项目释放 GPU，等待空闲后再继续。同一时间只启动一个等待程序。

```bash
source scripts/env.sh
python -m webshop_rl.shared_run fsdp runs/fsdp_replica
python -m webshop_rl.shared_run stack runs/stack_replica
CUDA_VISIBLE_DEVICES="" python -m webshop_rl.analyze_crossover runs/stack_replica
```

FSDP2 基准读取本机 runs/frozen12 的采样数据和 runs/fixed_plan 的第一个批次单卡梯度，恢复到最新完成的对照项。stack 让 GPU 0 保留原配置，GPU 1 全程启用独立轨迹推进、共享权重文件和选择性重计算。两路从第 12 步独立训练至第 24 步。每步仅更新一次，结束后导出 actor 和开发集结果。遇到让卡请求时丢弃尚未完成的采样或反向计算，对已完成的优化器更新保存主权重、AdamW 和随机状态。中途保存需要每路约 17.3 GiB 空间。运行时的检查存在时间窗口，无法保证在其他作业启动前预先让卡。

如需手动停止并取消自动等待，在受管实验根目录创建 PAUSE 文件。等进程退出后，将 PAUSE 改名并对同一目录再次执行相应命令即可继续。已完成的目录有 DONE 标记，请用新目录复跑。此前的普通训练、短基准和直接调用底层脚本不含此自动等待逻辑。

固定数据也可以由以下命令生成。在 GPU 空闲时运行，输出为新目录，不会改动基座。

```bash
source scripts/env.sh
export DEVICE=0
source scripts/gpu.sh
python -m webshop_rl.capture runs/new_frozen
python -m webshop_rl.fixed_bench runs/new_frozen runs/new_fixed
```

**训练系统实验**　[多轮调度与在线训练报告](reports/agentic_infra.md)和[交互对照图](reports/infra.html)记录了两次独立交叉实验。每次使用两张 L40S，分别从相同第 12 步断点恢复。当前仍保留同步采样和每次新建共享文件作为默认选项。

**任务效果**　[24 步续训与格式奖励消融](reports/extension.md)在预先留出的 128 个购物目标上比较了四个模型。基座、12 步、24 步保留惩罚和 24 步取消惩罚依次满分 18、28、31、33 个。两个第 24 步分支相差两题，无法据此判断奖励优劣。另见[训练信号和耗时分布](reports/extension_system.md)与[权重发布实验](reports/publication.md)。

用 Qwen2.5-1.5B-Instruct 在文本商店中检索商品、打开详情、选规格和购买。策略每轮只接收网页可见文本、可执行动作及两步历史。目标商品 ID、价格和正确规格只供环境判分、切分及离线审计。主指标是 15 轮内购买并获 WebShop 满分的任务比例。

实验设计见 [先导实验协议](reports/protocol.md)。项目使用 [verl-agent 上游脚本](https://github.com/langfengQ/verl-agent/blob/20bd331bdbc9026a5668e11362178e10ab7400c8/examples/grpo_trainer/run_webshop.sh)、[文本模拟器和模板](https://github.com/langfengQ/verl-agent/tree/20bd331bdbc9026a5668e11362178e10ab7400c8/agent_system/environments/env_package/webshop)、[WebShop 1K 数据](https://huggingface.co/datasets/HongbangYuan/webshop)和 [Qwen 固定版本](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)。源码快照在 upstream，项目逻辑在 webshop_rl。训练实际调用本机 verl 的 GRPO 优势估计、PPO 裁剪损失和低方差 KL。保留原始环境奖励及动作投影，自建双进程环境接口和同步训练循环。

可直接查看[12 步实验报告](reports/pilot_v5.md)、[环境判分审计](reports/environment.md)、[本轮配置](runs/pilot_v5/config.json)、[逐步记录](runs/pilot_v5/curve.jsonl)和[开发集基线](runs/pilot_v5/dev_000.json)。完整先导实验 pilot_v5 从基座重新训练，复用逐条重放通过的开发集基线。权重发布使用本机临时 safetensors 文件与具名 worker 方法。早期中断的更新未计入正式步数。

## 已装好环境时

在本目录执行以下命令。训练命令使用两个空闲 GPU，默认顺序为 0、1，可通过 DEVICE 调整。每个 run 都使用新的输出目录，以免覆盖结果。

```bash
source scripts/env.sh
sha256sum -c reports/data.sha256
python -m pytest -q
python -m webshop_rl.oracle --all
PYTHONHASHSEED=0 .venv-web/bin/python -m webshop_rl.options

bash scripts/train.sh --out runs/replica --steps 12 --every 6 --groups 4 --size 4 --budget 3072 >runs/replica.log 2>&1
bash scripts/verify.sh runs/replica
```

独立测试仅在开发集成功率与平均分同时改善后启用。执行 `bash scripts/eval_pair.sh runs/replica 012`，两张卡分别评估基座和已保存的模型。输出目录为 runs/replica/test_012。单独运行基座调试时可以使用以下命令。

```bash
source scripts/env.sh
export DEVICE=0
source scripts/gpu.sh
python -m webshop_rl.rollout --split dev --limit 8 --out runs/smoke
```

## 多轮 Agent 调度和在线交叉对照

训练命令可追加 `--pipeline-rollout`，让每条轨迹在获得环境反馈后继续生成。同一组的轨迹可处在不同轮次，全部完成后才会更新模型。评测沿用同步方式。此选项与 `--reuse-publish-slot` 独立，默认均关闭。当前实现依赖本地 vLLM 0.19.1 的引擎接口。

复跑下列[交叉对照](reports/crossover_protocol.md)需两张空闲 L40S。两个实验按顺序运行，各自从先导第 12 步重新开始。指标统计在 CPU 上完成。需要中止时，在对应实验根目录创建 PAUSE 文件。基准不保存中间训练状态，原断点和已完成的动作日志仍可用。

```bash
bash scripts/crossover.sh runs/retest_pub publication 8
bash scripts/verify_crossover.sh runs/retest_pub
bash scripts/crossover.sh runs/retest_agent rollout 8
bash scripts/verify_crossover.sh runs/retest_agent
source scripts/env.sh
python -m webshop_rl.crossover_view runs/retest_pub runs/retest_agent runs/retest.html
```

单独在 CPU 上核对历史动作和乱序调度时，执行以下命令。测试使用原格式惩罚和 4 条轨迹一组的训练日志。

```bash
source scripts/env.sh
CUDA_VISIBLE_DEVICES="" python -m webshop_rl.check_pipeline runs/paired24/keep/train_{013..016}.jsonl
```

## 第 12 步后的格式惩罚消融

使用固定的 pilot_v5 断点和[预先指定的实验方案](reports/extension_protocol.md)。两张空闲的 L40S 各承载一个独立实验。keep 每个格式不合规的动作扣 0.1，remove 从第 13 步起取消此项。两边都做完整的优化器更新，即使某一步只有 KL 提供梯度。执行前为两个断点、临时写入和导出模型预留约 90 GiB 空间。下面用新目录演示重新运行。

```bash
bash scripts/extend.sh runs/paired_replica
bash scripts/confirm.sh runs/paired_replica
bash scripts/verify_extension.sh runs/paired_replica
```

已有结果在 runs/paired24。只复核这批结果时执行 `bash scripts/verify_extension.sh runs/paired24`，无需 GPU。脚本在 CPU 核对最新断点，在独立模拟器重放新增轨迹，重算优势、耗时分布和配对统计。仅有动作与长度摘要的日志无法重新反向传播。

若两组都需要让卡，执行 `touch runs/paired_replica/{keep,remove}/PAUSE`，按实际实验目录替换路径。每组的最近完整状态在各自子目录。恢复时保留 --colocate、原 --arm 和 --budget 3072，--resume 指向该组目录，--out 另选新目录。第一次启动两组的脚本只接受全新目录。

## 权重发布基准

在 4 步真实在线更新中，向同一 vLLM worker 发布同一版参数，原路径与复用路径的累计耗时分别为 25.79 秒和 9.21 秒。**发布阶段减少 64.3%**。整步收益尚待独立长跑确认。详见[基准报告](reports/publication.md)。

训练默认每次新建临时文件。追加 `--reuse-publish-slot` 可在同步发布中复用一个共享内存文件。单个训练进程需要约 2.88 GiB 共享内存用于保存当前权重。此优化要求本机、串行发布、worker 同步完成加载且无旧请求在运行。该文件只在运行期间存在，不能用作恢复断点。

以下两项基准各使用一张空闲 L40S，按顺序执行。首项交替加载两个真实模型，对比整个 worker 参数摘要与固定提示的生成结果。第二项从原先导实验第 12 步恢复，做 4 次在线更新，每步用两种方式发布同一批新参数。后者仅记录耗时、摘要和动作，保留原始断点，不保存新的训练断点。

```bash
DEVICE=0 bash scripts/bench_publish.sh runs/paired24 runs/publish_replica
DEVICE=0 bash scripts/bench_online.sh runs/online_pub_replica
```

## 暂停与恢复

训练在进程内首次完整更新、每个评测点和收到暂停指令时保存滚动断点。latest.pt 约 17.3 GiB，包含 FP32 主权重、AdamW 状态、已完成步数、版本号和随机数状态。固定参考模型始终从原始基座加载。actor_NNN 是单独的 BF16 推理权重。

需要让卡时，创建当次运行的 PAUSE 文件。采样阶段在交互轮次之间响应，反向传播阶段在微批之间响应。正在进行的完整优化器更新会先完成。脚本将最近完整步写入临时文件，刷盘后原子替换 latest.pt。等待日志出现 committed training state，进程退出后检查显存。机器突然断电或强制终止只能恢复到此前已写好的断点。

```bash
touch runs/replica/PAUSE
tail -f runs/replica.log
```

以下示例从已暂停的 replica 续到总计 12 步。新目录继承断点之前的训练和评测记录，保留原目录。分组、种子、学习率等参数必须与原运行保持一致。

```bash
bash scripts/train.sh --resume runs/replica --out runs/replica_resume --steps 12 --every 6 --groups 4 --size 4 --budget 3072
```

中途丢弃的未完成批次会按原任务种子重新采样。即便优化器状态一致，GPU 并行调度仍可能让采样结果变化。对同时有 latest.pt 和对应 actor_NNN 的评测点，可运行 `python -m webshop_rl.verify_state runs/replica` 核对权重和优化器。要独立验证恢复入口，可执行 `CUDA_VISIBLE_DEVICES="" python -m webshop_rl.check_resume runs/replica` 在 CPU 上载入最近提交的状态并核对参数和步数。该操作需要足够的主机内存。

## 首次重新部署

此机器的 if 环境提供 PyTorch、verl、Transformers 和 vLLM。环境进程使用 Python 3.10、Java 11、Anserini 0.21、spaCy 3.7.5 和 en_core_web_sm 3.7.1。用 pyjnius 直接调用 Pyserini 自带的 SimpleSearcher，省去稠密检索依赖。构建脚本复制上游文本环境至 .vendor，替换 Lucene 包装类并禁用图像分支。原始模板和计分源码保留。运行期间不需要联网。

```bash
source scripts/env.sh
bash scripts/install_web.sh
bash scripts/index.sh
python scripts/model.py
```

## 复验范围

verify.sh 检查数据文件哈希、运行单元测试、统计成败混合组与格式惩罚、逐个检查权重和分词器、比较同一批开发目标，并在独立模拟器中重放动作。重放检验的是给定动作后环境的返回值。重新采样受并行推理调度和浮点误差影响，即使设置随机种子也可能产生不同轨迹。

## 如何读结果

- 训练目录里 config.json 记录 GPU、模型 revision、框架版本及参数。curve.jsonl 每行对应一次真实在线采样和更新。actor_NNN 可用 Transformers 或 vLLM 加载。使用 latest.pt 恢复训练状态。
- dev_NNN.json 汇总开发集，配套 jsonl 保留各步投影后的动作、长度、是否可执行及终局商品。可用 replay 在独立环境逐条重放，检查成功数、超时和规格。训练样本在内存中保留原始采样 token 和对应 logprob，写盘时仅保留可审计的动作摘要。
- won 为环境满分率，score 为平均环境分。hit 表示目标出现过，opened 表示曾打开，exact 表示最终买到目标 ASIN，options_ok 进一步要求选中所有指定规格。环境会对文字做模糊匹配，因此满分率和精确匹配率有时不同。
- valid 是上游标签规则通过率，executable 是实际满足环境执行条件的比例。mixed 仅统计同组内既有满分又有失败的目标。即便 mixed 为零，格式惩罚仍可能产生非零梯度。训练调度只处理完整组，每次更新后重载 vLLM 全部参数并清空旧前缀缓存。
- 评价采用相同任务、温度和采样种子。置信区间按目标商品配对抽样，描述任务不确定性。它不能估计多训练种子波动。
