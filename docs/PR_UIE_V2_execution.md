# PR-UIE-V2 执行记录

用户授权：实现 2026-11-29 版完整方案，部署 school-gpu，并上传对应仓库。日期 2026-11-30。

原方案保存于 PR_UIE_V2_user_plan_2026-11-29.md。新实现独立位于 uiev2/，使用 GLCTF+CSE-DR+MCWDC 完整模型。没有把旧 1/255 预算或冻结主干约束带入新实验。

## 已核验

- 服务器 school-gpu；工作目录 /home/user/PR-UIE-V2-20261130；环境 /home/user/Conda/CDF_FFT/bin/python，PyTorch 2.1.0+cu118。
- GPU 0 可用显存约 20 GiB，容器无既有计算进程，物理 GPU 利用率约 88–90%，可能与宿主共享；不会终止其他用户进程。
- 三项 CPU 模型测试通过：非方形前向/反向、局部色度基梯度、合成条件监督、状态复制重放和初始化颜色一致。
- 实际全部参数：S(base24)=1,519,517；B(base32)=2,650,413；L(base40)=4,094,525。与原目标 3.5–4.0M 不同，报告实际值，不为满足目标而无依据加层。

## 模板必要修正

1. local_coeff 与 local_basis 同时零初始化会产生双线性死分支。系数随机小初始化，基保持零，初始输出仍为恒等映射，且首步基可学习。
2. 全局/局部色度通道中心化，避免色度分支改变对数平均亮度，使亮度和色度的定义一致。
3. 细节噪声代理读取梯度与拉普拉斯近似；原模板第二项只是横向梯度绝对值。
4. 按正文定义使用两张合成视图恢复损失之和乘 0.5；去掉模板重复的 0.5。
5. 随机平滑场由 8×8 随机场上采样，替代趋于常数的全分辨率白噪声平滑；背景光随机覆盖蓝/绿/黄方向，参数仍为合成控制量。生成器工作在 sRGB，不宣称为实测光学模拟。需可视检查。
6. eval 前向不计算 condition/content 训练头；导出时删除其参数，分别报告训练和部署参数。

## 数据定义

五域为 LSUI/UIEB/UFO-120/EUVP-s/EUVP-d。使用原目录配对，UFO 仅在参考尺寸更大且同宽高比时以 Lanczos 缩至输入尺寸，空间不匹配不静默处理。LSUI 沿用旧 train/tune/utility 的 train/val/test 角色，全部 risk_calib 场景及与其重复的跨库图保守排除。旧 utility 已用于历史方法开发，报告复用留出集，不宣称全新盲测。

全库输入/参考哈希、pHash/dHash 和序列近邻候选做连通聚类，完整组若跨 split 则整组排除，而不是把 test 移入 train。新 manifest 保留原始路径、来源、分辨率、对齐方式、重复簇与排除原因。该自动审计不能证明所有场景独立，裁剪/未识别连续帧仍需进一步核查。联合训练各域不是零样本跨域实验。

## 命令

在服务器工作目录中运行：

```bash
export PATH=/home/user/Conda/CDF_FFT/bin:$PATH
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -m uiev2.data
python -m pytest tests/test_uiev2.py -q
python -m uiev2.train --run-dir results/v2/R1_B --base 32
python -m uiev2.train --run-dir results/v2/R1_B --base 32 --resume
python -m uiev2.evaluate --checkpoint results/v2/R1_B/best.pt --output results/v2/R1_B/test.csv
python -m uiev2.evaluate --checkpoint results/v2/R1_B/best.pt --input input.png --output enhanced.png
```

每 2k update 在固定 256×256 验证集上以五域宏平均 PSNR 选择 EMA checkpoint，test 不参与选模。每 1k 保存 latest，含模型/EMA/优化器/RNG/清单/配置；训练记录每 10 步。保留完整 240k、有效 batch32、256/384/512 三阶段与 5k warmup。主配置 BF16，real 与合成分支分次反向减少显存；两张合成图之间的内容一致性仍联合反向。

R1/B 和 R2/L 优先；单 GPU 根据显存与速度测量串行调度，避免两个大模型争抢。R3/S、R4 保真微调、检测实验按主实验完成情况推进。用户已确认当前 EUVP 无参考版本仅有 test，因此 R5 从本轮执行中移除，不使用测试图训练。R4 采用 40k update、lr2e-5、warmup1k、512裁剪、纯 MSE 保真目标，关闭反事实分支；这是对原文未指定微调损失的实施选择，必须与微调前模型同时比较。

## 初始动态检查与队列

真实五域数据 6 步检查完成；截断验证的 PSNR 仅用于检查管线，不报告为模型成绩。首轮恢复对照失败：model 最大差0.0004498、EMA约1.74e-6。排查确认从第一步的反向就有差异、采样与 Python/CPU/CUDA 随机状态一致。启用 torch.use_deterministic_algorithms(True) 后，3+3恢复与连续6步的 model、EMA差均为0，没有放宽验收阈值。

B/L模型256、384、512的三视图训练显存探针通过，峰值约7.3–10.3GB。短探针包含启动开销且受共享物理GPU负载影响，不能直接当论文效率成绩；保守估计每个240k模型可能需要数周，实际以训练JSONL修正。

五域配对数据共自动排除3084对，保留 train9543 / val864 / test1033 对。每域与场景数以服务器 manifest.json 为准。数据清单初稿来源/原始划分元数据曾有标注错误，训练角色本身未改变；初始少量训练与日志已归档为 R1_B_initial_metadata，补全元数据后重新开始，保留重启原因。

顺序队列入口 uiev2.queue：R1_B→R2_L→R3_S→R4_fidelity，主模型均240k；R4只依据验证集比较B/L。训练持续中，不能把本记录称为完整实验结论。正式训练阶段在第一步保存状态，之后每1000步保存。最终代码上传独立分支 codex/pr-uie-v2-20261130，默认主分支不覆盖；代码实现与训练完成是不同里程碑。

正式指标当前集成 PSNR、SSIM；LPIPS、UIQM、UCIQE、MUSIQ、DUO 检测需要独立实现与环境验证，未运行不得填入数值。原尺寸推理与 resize256 评测分开。正式对比旧模型要按同一清单重评分，旧 LSUI Tune 30.084 不能作为五域平均基线。

仓库 origin 为 https://github.com/ZhichengZhang2006/TTA-UIE 。仅提交本次文件和明确的摘要，不提交训练数据、checkpoint、归档或其他未跟踪的历史修改。训练完成后补充最终结果与配置，当前状态以运行日志为准。

## 用户更新：先做较短完整模型试验

用户在确认正式单次更新约14秒后选择先做短实验。已停止并保留原240k队列及R1断点，采用 configs/pr_uie_v2_pilot.json：完整B架构、三个创新模块全部启用、seed2026、300updates、effective batch8、micro4、256×256、30步warmup、每50步全量验证与保存、EMA仍0.999。B/L/S与40k保真微调不在这个短试验内自动继续。

初次切换因旧GPU进程退出后驱动尚未释放而失败（driver shutting down），原日志保留。检查确认旧进程退出、独立CUDA探针恢复正常后才重启，未修改模型来绕过环境错误。阶段间增加10秒释放等待。无参考EUVP仅作为test，遵循用户对本地版本的说明。

同清单测试基线已完成：原图五域宏平均PSNR18.42255、SSIM0.794733；旧LSUI单域U-Net为24.69945、0.880597。短试验使用五域联合训练，只能视为不同系统/训练预算对照，不能用其归因创新。旧模型没有按新多域协议重训。

短试验结束后，使用按验证宏平均选出的EMA checkpoint运行完整新测试清单并导出TorchScript；通过 uiev2.report 生成逐域结果、组bootstrap区间和解释边界。EMA0.999对仅300步的实验仍强烈混入初始化，成绩只能用于初步管线与可学习性检查，不等价最终潜力评估。

## 已完成的300步短训练

300/300更新完成，训练及验证总耗时1107.39秒（约18.46分钟）。最优EMA在第300步，验证宏平均PSNR20.45761。测试1033对、五域等权宏平均：EMA模型19.83094 dB/SSIM0.809641；固定末步非EMA权重诊断20.91136/0.832817。原图18.42255/0.794733，旧LSUI模型24.69945/0.880597。两种新权重均未达到旧系统宏平均；不能据短预算判断最终方法胜负，也不能声称已验证三个组件的独立贡献。

EMA测试逐域PSNR：EUVP-d17.36957、EUVP-s24.01360、LSUI17.51132、UFO22.42222、UIEB17.83801。原始权重逐域：21.15653、22.65626、20.05527、22.03252、18.65624。原始权重只作固定末步诊断，不用测试分数选择替换主EMA结果。

训练参数2,650,413；去除训练辅助头后部署参数2,595,687。TorchScript在两种尺寸通过atol/rtol1e-5检查；独立审查对非方形及batch2输入发现最大误差0。checkpoint与inference.ts已下载至本地checkpoints/pr_uie_v2_pilot（不提交大权重到Git仓库）。

LPIPS采用pyiqa0.1.15.post2的lpips-vgg，RGB[0,1]，相同图像距离0自检通过。HuggingFace下载不可达后，从原作者richzhang/PerceptualSimilarity官方仓库取得小型校准权重，SHA256 a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868与库预期匹配；所有最终权重缓存位于/home/user/.cache/torch。完整感知评测完成后数值由生成报告记录，不能以PSNR替代感知距离。

完整240k、L/S模型、40k微调、多种子、UIQM/UCIQE/MUSIQ、SQUID和DUO没有在本次短试验中完成，保持待执行标记。R5按用户本地数据版本说明取消。原240k运行和初次元数据运行的历史记录都保留。

全部1033对LPIPS-VGG已完成，五域等权平均0.280754；逐域EUVP-d0.316362、EUVP-s0.263762、LSUI0.338171、UFO0.262717、UIEB0.222760。该项没有旧模型同指标对照，不能声称感知质量提升。CPU计算偏慢，训练与其他GPU评测结束后改用空闲GPU完成，实际设备记录在test_lpips.json。

已从逐图CSV重新计算每域PSNR，与JSON汇总精确一致；1033张全部计入，没有只报正收益。固定样本可视化可见EMA仍残留较多输入色偏，符合短预算下输出接近输入的现象。与原图相比宏平均PSNR增加1.40839dB，与旧系统相比低4.86850dB；终点原始权重比EMA高1.08042dB，但这个差值不能单独证明全部差距由EMA造成。

本地完整评分与日志位于results/pr_uie_v2_pilot；生成报告见reports/PR_UIE_V2_pilot_2026-11-30.md。原始checkpoint、推理文件、逐图分数和图像保留在school-gpu:/home/user/PR-UIE-V2-20261130/results/v2/pilot_B300。已完成本轮用户选定的短实验；后续长训不自动启动。
