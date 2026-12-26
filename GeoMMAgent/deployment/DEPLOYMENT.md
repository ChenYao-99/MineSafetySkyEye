# 团队部署与验收记录

## 团队统一安装

新成员使用 [setup_runtime.ps1](setup_runtime.ps1) 安装，脚本按两份锁定清单建立独立环境。

| 环境 | 用途 | 验证时使用的 Python | PyTorch 安装口径 |
| --- | --- | --- | --- |
| `GeoMMA` | 网页后端、报告与归档 | 3.11.0 | [工作台锁定清单](requirements.GeoMMA.lock.txt)，PyTorch 2.11.0，工作台无需 GPU |
| `lmhld` | 影像分割与检测 | 3.10.20 | [检测 GPU 锁定清单](requirements.lmhld.cuda124.lock.txt)，PyTorch 2.5.1 的 CUDA 12.4 构建（`2.5.1+cu124`） |

当前安装方式面向 Windows x64。请把合仓源码及运行目录放到 D 盘，准备上述两种 Python 和支持 CUDA 12.4 构建的 NVIDIA GPU 驱动。安装脚本会检查检测环境的 CUDA 版本和可用性。下面的两个 Python 路径是示例，请换成本机实际路径。在仓库的 `GeoMMAgent` 目录执行：

```powershell
$runtimeRoot = 'D:\MineSafetySkyEye-runtime'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\deployment\setup_runtime.ps1 `
    -AgentPython 'D:\Python311\python.exe' `
    -DetectorPython 'D:\Python310\python.exe' `
    -Destination $runtimeRoot
```

锁定清单记录安装时应使用的具体包版本。项目原有的 `lmhld` 开发环境实测为 PyTorch 2.5.1 的 CUDA 11.8 构建，作为既有环境和实验记录保留。PyTorch 为同一个 2.5.1 版本提供了不同 CUDA 构建。团队新装以本节的 CUDA 12.4 构建为准，复现历史实验时查看该次实验记录中的实际环境。[PyTorch 2.5.1 官方构建说明](https://docs.pytorch.org/get-started/previous-versions/)

`*.environment.json` 和 `requirements.lmhld.lock.txt` 记录既有环境。部署脚本读取 `requirements.GeoMMA.lock.txt` 与 `requirements.lmhld.cuda124.lock.txt`。

## 配置运行资产并启动

1. 从团队共享渠道取得需要的模型，按 [模型登记文件](../../LMHLD/model_registry.json) 的相对路径与 SHA-256 配置到 `LMHLD/models_prior/`，也可设置 `KAT_MODELS_ROOT`。检测端部署检查使用 `upload:mine` 对应的权重。
2. 按团队的评估隔离规则在检测目录中配置 `datasets/mine_benchmark_20261002/mine_case_registry.json`。对应的辅助保留集索引位于 `datasets/input_reserve_registry.json`。训练集或区域评测数据按需设置 `KAT_DATA_ROOT` 与 `KAT_TILED_ROOT`。
3. 仍在 `GeoMMAgent` 目录执行下方命令。`doctor.py` 检查检测环境、默认权重和保留集索引。`-CheckOnly` 检查启动文件和解释器路径。`-LocalFactsOnly` 选择本地事实汇总模式。

```powershell
$runtimeRoot = 'D:\MineSafetySkyEye-runtime'
$launch = @{
    AgentPython = Join-Path $runtimeRoot 'GeoMMA\Scripts\python.exe'
    DetectorPython = Join-Path $runtimeRoot 'lmhld\Scripts\python.exe'
    DetectorDirectory = (Resolve-Path -LiteralPath '..\LMHLD').Path
}
& $launch.DetectorPython -B .\deployment\doctor.py --role detector --source $launch.DetectorDirectory
.\deployment\launchers\start_demo.ps1 @launch -CheckOnly
.\deployment\launchers\start_demo.ps1 @launch -LocalFactsOnly
```

从 [本地工作台](http://127.0.0.1:5100/) 打开页面。检测服务默认使用 5101。手动启动的部署可通过 `.\deployment\launchers\stop_demo.ps1 -DetectorDirectory $launch.DetectorDirectory` 停止。桌面窗口沿用两套环境，入口见[桌面说明](../desktop/README.md#在团队安装环境下启动)。

## 验收范围

历史验收在同一台 Windows 电脑上重装了两个虚拟环境，并使用独立源码副本和现有 D 盘模型及参考资产。检查范围包括既有开发影像任务、工作负载、报告归档与故障恢复。组员电脑的安装、驱动和首个检测任务需要按上述步骤分别验证。旧回执、数据和权重按团队资产管理规则配置。

## 2026-10-07：可配置本地部署与实际任务验收

正常启动使用 Waitress 3.0.2，默认仅监听 127.0.0.1。依赖锁与安装脚本已经包含该版本；
KAT_DEBUG 仍用于明确选择开发调试。请求缓冲与临时文件保持在 D 盘。

解释器、检测仓库目录及两端口可指定；后台启动、重复启动检查和停止均核对实际来源目录：

```powershell
.\deployment\launchers\start_demo.ps1 -NoBrowser -LocalFactsOnly -AgentPython D:\path\GeoMMA\Scripts\python.exe -DetectorPython D:\path\lmhld\Scripts\python.exe -DetectorDirectory D:\path\LMHLD -BackendPort 5118 -DetectorPort 5119
.\deployment\launchers\stop_demo.ps1 -DetectorDirectory D:\path\LMHLD -BackendPort 5118 -DetectorPort 5119
```

LocalFactsOnly 明确选择本地量测与事实汇总，不发起云端可用性探测或报告生成；健康接口与报告
保留模式及降级标记。默认未选择该开关时仍为原来的可选云端流程。
若恢复数据库，可在启动前设置 KAT_CASE_ARCHIVE_PATH 为 D 盘备份恢复文件的绝对路径。
更换恢复路径前停止本项目服务，避免继续复用旧数据库的工作进程。

当前同机复制部署已实测中文和空格路径、独立依赖环境、固定默认权重、8 项实际影像任务、
12 请求并发的成功/忙碌响应、413/400 输入拒绝、数据库完整备份与不同路径恢复。
新增20分钟无重启工作负载共75轮，实际工作PID保持一致，晚期RSS增长约后台0.16MiB、
检测2.66MiB，显存预留增长0。最后一次身份/内存采样在1190秒，之后完成既定空闲间隔。
验收总耗时还包含备份、恢复和重新启动，不把这些算作无重启时间。

此前逐文件清单在后续浏览器部署重建时被覆盖，随后重建118项清单，并核对改变文件的旧版本
与运行当时的检测端聚合指纹完全一致；记录保留重建来源与限制。20分钟运行的启动指纹、
实际PID和运行日志仍保留，后续源码与资产清单单独注明范围。实际浏览器完成原始GeoTIFF上传、GPU检测、
同次归档、人工意见和JSON下载，意见为内部功能测试。保留集保护与新作业依据接入分别核验。

这些证据不是另一台净机安装、24小时稳定性、专业用户试用或事故识别准确率证明。
复制部署为默认上传模型的限定验收包，未打包全部可选模型或源域内置评测影像。
回执位于 cache/portable_task_acceptance_20261007。

## 2026-10-07：持续运行与故障恢复补验

独立副本完成一小时无重启验收：8类真实公开开发影像任务、227轮连续归档，
工作进程身份保持一致；3607.89秒只统计连续负载，备份和恢复耗时另计。
运行当时的逐文件清单保存在 `qualified_workload_release_manifest.json`，后续修改另行核验。
这些结果仍属于同机工程验收，未证明24小时可靠性或独立事故识别准确率。

本地API拒绝外站、`null`来源和不一致主机请求。请从启动后的HTTP网址使用页面；
直接打开HTML时会显示本地网址提示。完整备份下载与中途取消都会清理服务器临时副本。
启动前检查默认权重、GPU、保留集索引、前端副本和已有数据库完整性；不兼容的SQLite不会被修补。
归档与备份新增空间检查，D盘空间不足时明确返回错误。

检测进程退出后，可重新运行同一条 `deployment/launchers/start_demo.ps1` 启动命令恢复检测服务。
后台与已有归档保持运行；被其他进程占用的检测端口不会额外拉起实例。
若指定的 `KAT_CASE_ARCHIVE_PATH` 与运行中的后台不同，启动器会拒绝复用，避免误用旧归档。

恢复备份到一个**尚不存在的新文件**，然后停止本项目服务、切换归档路径并启动：

```powershell
& D:\Miniconda3\envs\GeoMMA\python.exe deployment/restore_archive.py --source D:\backup\case_archive.sqlite3 --destination D:\GeoMMAgent\data\restored_archive.sqlite3
```

恢复工具先建立一致快照，检查SQLite结构、外键、全部报告快照哈希、报告身份、复核对象和版本连续性，
通过后原子发布到新路径；不会覆盖已有数据库及其日志。已有235份报告、6条复核意见的工程备份已实测。

后台默认监测自己启动的检测子进程。子进程退出且端口空闲时会自动恢复，5分钟内最多尝试3次；
端口被占用时保留现有进程并显示状态。可用 `KAT_AUTO_RECOVER_DETECTOR=0` 关闭自动恢复。
自动恢复只处理已退出的子进程；仍存活但卡住的检测进程会继续显示不可用，需通过正常停止、启动流程处理。

最后源码通过72项Python检查，另含7种启动拒绝契约；实际浏览器、手动及自动检测故障恢复分别保存回执。
证据与适用范围见 `cache/engineering_hardening_20261007/final_acceptance.json`。

## 2026-10-07：单期影像参考尺度

单期上传默认仍按原图尺度分析。矿区模型可以显式选择“约10米参考尺度”：
使用已核验的10米开发输入作为空间尺度参考，以有效观测加权面积平均缩小高分辨率输入，
再把检测结果显示回原图。该选项不表示已核实旧权重的全部训练数据都是10米。

需要文件地理参考或明确提供的米/像素、至少约320×320米上下文；拒绝粗于10米的输入，
也拒绝其他模型和双期参考尺度请求。源影像范围不变，四舍五入后的实际分析像元尺寸写入结果。
混有缺测像元的分析单元会被排除，并记录新增的推理排除范围。

归档、GeoJSON和CSV保留空间尺度及精度限制。投影回原图不增加边界细节，不能把2.5米显示像元
解释为2.5米事故边界精度。受控重复采样的对照只验证同一信息的结果一致性；真实高分辨率
传感器识别率、跨矿召回与低误报仍需独立数据验收。回执位于 `cache/spatial_reference_acceptance_20261007`。

单期叠加图现在与报告面积和实例几何使用相同的小连通域过滤，返回字段分别记录原始阈值像元、
实际显示像元及被过滤的小组件像元；原始阈值和权重未变。参考尺度排除的额外像元也与源文件
真实NoData分开记录；兼容字段 `nodata_pixels` 表示全部分析不可用像元。
