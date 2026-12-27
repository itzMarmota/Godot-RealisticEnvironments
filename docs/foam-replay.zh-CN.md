# 泡沫回放与验证

[English](foam-replay.md) · [优化路线图](ocean-foam-roadmap.zh-CN.md)

## 在场景中定位问题

运行 `demo/ship_water_debug.tscn`，选 **Rowboat**、10 m/s 风速和 8 m/s 巡航。用鼠标右键旋转到船尾上方，滚轮拉远。**F1** 隐藏面板，**F2** 逐项切换，空格暂停。

1. 对比 **FFT Sources** 与 **Whitecaps**，看各频段这次生成的泡沫和累积后的自然白沫。前者显示每次更新的输入并放大 12 倍。各层更新间隔不同，不能直接当成每秒生成速率。
2. **Wake Sources** 把本步新增卷气量放大 12 倍。**Submerged Air** 显示深浅两层含气量之和。**Active Front**、**Wake History** 和 **Wake Foam** 分别显示白浪前缘、露出的残沫和总覆盖率。可单独切换 **Entry**（入流）、**Separation**（分离）、**Wake crests**（尾波破碎）和 **Deposits**（回落与排水）。取消 **Delayed rise** 让空气立即浮出。切换后在下一物理步清空旧尾迹。暂停时先恢复运行。
3. 对比 **Target Area**、**Filtered Area** 和 **Foam Weight**，分别检查目标覆盖率、纹理过滤后的面积和乘以泡层不透明度后的混合权重。**Orbital Flow** 显示不含平均漂流的 FFT 轨道速度，**Probes** 标出浮力探针及其采样水位。
4. **Wet Flow**（28）用颜色和亮度显示相对流动的方向和速度。**Wake Curl**（29）用橙蓝两色区分旋转方向。取消 **Wet transport** 可对照仅随平均漂流移动的尾迹，切换时会清空旧尾迹。

## 固定步长回放

在项目根目录运行以下 PowerShell 命令。需要 Godot 4.8 Forward+。首次打开项目时先让编辑器完成导入。

```powershell
$godot = 'D:\Godot_v4.8-stable\Godot_v4.8-stable_win64_console.exe'
$replay = @('--windowed', '--fixed-fps', '60', '--disable-vsync', '--script', 'res://demo/foam_replay.gd', '--')
foreach ($variant in 'full', 'drift', 'turn', 'stop', 'instant', 'no-contact', 'fallback', 'no-foam') {
    & $godot --resolution 1600x900 @replay stills $variant
}
& $godot --resolution 1600x900 @replay movie full
& $godot --resolution 1600x900 @replay movie turn
& $godot --resolution 960x540 @replay stills reverse caravel
& $godot --resolution 1920x1080 @replay profile full
& $godot --windowed --script res://demo/foam_coverage_test.gd
& $godot --windowed --disable-vsync --script res://demo/whitecap_test.gd
& $godot --windowed --disable-vsync --script res://demo/air_rise_test.gd
& $godot --windowed --disable-vsync --script res://demo/foam_transport_test.gd
```

结果写入 `build/foam/wet/<方案>-<模式>/`。可选的第三个参数指定船型，支持 `rowboat`（默认）、`simple` 和 `caravel`，后两者会在目录名后追加船型。再次运行同一组合会覆盖同名文件。

- 对比 `full` 和 `drift` 可单独观察湿泡沫输运和船艉脱涡的作用。两者均保留平均漂流、含气层扩散和延迟浮升。
- `turn` 在第 120–480 帧按正弦曲线改变目标航向。`stop` 在第 240 帧将目标速度设为零，让船逐渐减速。两者均跳过直航截面统计。
- `reverse` 从静止开始以 −8 m/s 为目标速度倒车，相机和测量截面随航行方向翻转。
- `instant` 让空气立即浮出。`no-contact` 关闭两项水线卷气。`fallback` 关闭局部三维流体以验证简化船型。`no-foam` 把泡沫强度设为零，仍显示水雾和飞沫。

| 模式 | 结果 |
|---|---|
| `stills` | 第 248、346、435、598 帧 PNG。第 598 帧读取交互图，最后暂停并逐项输出 `viewNN.png`，对应[海洋插件的视图编号](../addons/gre_ocean_system/README.zh-CN.md)。 |
| `movie` | 第 180–598 帧每两帧保存一张 JPEG，共 210 张。按 30 fps 播放为 7 秒。 |
| `profile` | 跳过前 180 帧，随后统计 420 帧主视口 GPU 时间、物理及更新阶段的 GPU 时间戳间隔、设备内存用量。输出中位数和 P95。计时不截图、不读回贴图，各时间段不能直接相加。 |

每个方案固定初始海况、目标航速和相机轨迹。船仍由浮力求解器驱动。用 `track.csv` 对齐帧号、位置、垂向速度、俯仰、船体原点处由邻近探针估算的水面高度和最新查询年龄。异步查询和粒子并行累积会带来小幅差异，先核对航迹再比较画面。仅漂流对照与完整方案共用显存分配、波面采样和输出流程，计时差值只反映新模型的部分开销。

## 判读

直航截面沿航向平均 1 m，左右各取 8 m。宽度只统计覆盖率超过 0.25 的部分。向两侧摊开的薄沫可能低于阈值，因此还要看包含薄沫的覆盖率积分，以及覆盖率加权方差的平方根。第 598 帧距船体中心后方 20 m 处，横向标准差从 0.87 m（`drift`）增至 1.98 m（`full`），积分从 0.700 m 变为 0.753 m。两次回放的航迹记录完全一致。这些数值仅描述本次航迹。

`foam_transport_test.gd` 在间距 0.25 m 的 128² 平面网格上跨纹理接缝注入两股带剪切的外向流，随后分别以每秒 30、60、120 步单独运行输运 10 秒。每秒检查状态非负、有限，分别累加未过滤的表面残沫和深浅两层含气量。最大相对误差为 0.000216%，横向均方根距离由约 0.66 m 增至 1.21 m。测试排除了生成、衰减、层间交换和移动窗口边界损失。船艉脱涡采用近似模型。已检查三种船型的直航、倒车、转弯和减速画面。大帆船的尾迹比两种小艇更宽、更连续。多船相遇时局部三维求解器切换船只的过程仍需单独验证。

`whitecap_test.gd` 在 30/60/120 fps 下使用四个 256² 的 FFT 频段，预热 6 秒，之后 60 秒内每秒读取一次最终面积 mip，假设频段独立来估算总覆盖率。检查静水、时间步敏感度、变风后频谱槽的重用。`air_rise_test.gd` 在纹理环绕接缝处单次注气，将 GPU 含气总量与两阶段衰减解析解对照，检查波场保持为零，并测试相机跳转、随水漂移、转向和切换来源后重置。

独立测试使用和海面相同的着色函数与默认贴图，在两种风向、21 档面积、13 档 LOD 上逐项检查 65,536 个采样。首尾值必须精确，平均面积和混合权重的绝对误差上限为 0.02。该测试不衡量画面亮度。更换纹理或修改混合权重时需要重新验证。
