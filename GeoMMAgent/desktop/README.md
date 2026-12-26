# 矿安天眼桌面工作台

Windows本机原型，采用pywebview 6.2.1和系统已有WebView2。独立窗口打开原有本地页面，
再加载桌面专用的`workbench.css`和`workbench.js`，重排同一组控件。
桌面布局在独立窗口里加载，数据和分析接口来自同一工作台。

## 工作台布局

- 左侧按任务导航：影像检测、变化分析、智能体问答、案例归档、安全知识库、模型评测。
- 影像检测以大幅视图为中心，可切换原图/候选叠加，直接拖动圈定监测范围。
- 右侧按“分析设置 / 检测结果 / 复核报告”分组。高级尺度与输入条件折叠保留，
  检测后突出“生成复核报告”，重新检测作为次要操作。
- 变化分析分为两期影像、变化结果与报告面板；案例库常驻，记录/报告/人工复核以页签切换。
- 顶部操作指引说明完整流程；文件、尺度、服务状态与当前归档案例均有独立位置。
- 字体、间距、按钮和空态统一，1000×720与1440×900工作区均完成布局检查。

## 在团队安装环境下启动

先完成[团队统一安装](../deployment/DEPLOYMENT.md#团队统一安装)和[运行资产配置](../deployment/DEPLOYMENT.md#配置运行资产并启动)。桌面窗口使用 WebView2，并在 `GeoMMAgent/cache/desktop_runtime` 下安装独立的窗口依赖。以下命令从 `GeoMMAgent` 目录执行：

```powershell
$runtimeRoot = 'D:\MineSafetySkyEye-runtime'
$agentPython = Join-Path $runtimeRoot 'GeoMMA\Scripts\python.exe'
$detectorPython = Join-Path $runtimeRoot 'lmhld\Scripts\python.exe'
$detectorDirectory = (Resolve-Path -LiteralPath '..\LMHLD').Path
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\desktop\install.ps1 -BasePython $agentPython
$desktopPython = '.\cache\desktop_runtime\Scripts\pythonw.exe'
& $desktopPython -B .\desktop\app.py --agent-python $agentPython `
    --detector-python $detectorPython --detector-dir $detectorDirectory --local-facts-only
```

使用默认解释器的电脑可以在 GeoMMAgent 目录按下方命令编译启动器，双击生成的 `矿安天眼.exe`。关窗或再次双击即可停止桌面版。通过「工具」菜单打开网页版后，关桌面窗口只结束桌面会话。可在同一菜单选择「停止网页版」释放网页会话，或单独运行 `.\矿安天眼.exe -Mode Web` 启停网页版。

启动器使用现有的 Python 环境与模型。请将程序保留在 GeoMMAgent 目录，需要从桌面启动时可创建快捷方式。更新启动器源码后，可从项目根目录用 Windows 自带的 .NET Framework 编译器重新生成入口。

```powershell
& "$env:SystemRoot\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:winexe /optimize+ /codepage:65001 /reference:System.Windows.Forms.dll /win32icon:desktop\workbench.ico /out:矿安天眼.exe desktop\Launcher.cs
```

桌面端复用同一套 5100 和 5101 服务，导出文件放在 `data/desktop_exports`，同名文件自动编号。使用上面的显式参数直接启动时，可以在[部署说明](../deployment/DEPLOYMENT.md#配置运行资产并启动)查到对应的手动停止命令。启动日志位于 `cache/desktop/` 和 `cache/launcher/`。

## 验收入口

- `tests/test_desktop_host.py`：服务来源校验、启动不等待后台管道EOF、导出不覆盖、参数契约。
- `tests/browser_desktop_smoke.mjs`：真实WebView2文件导入、GPU检测、双期、本地报告及导出字节核对。
- `tests/desktop_native.ps1`：限定本项目窗口的截图或正常关闭，不操作其他应用。
