# 泡沫回放与验证

[English](foam-replay.md) · [优化路线图](ocean-foam-roadmap.zh-CN.md)

## 在场景中定位问题

运行 `demo/ship_water_debug.tscn`，选 **Rowboat**、10 m/s 风速和 8 m/s 巡航。用鼠标右键旋转到船尾上方，滚轮拉远。**F1** 隐藏面板，**F2** 逐项切换，空格暂停。

1. 对比 **Whitecaps (1km)** 与 **Wake Foam**，分别查看独立的自然白沫与船舶尾迹。**Whitecaps** 只控制可见性，保留两份历史。
2. **Wake Sources** 把本步新增尾沫放大 12 倍。**Stage A Front** 和 **Stage B Residue** 分别显示合成后的白浪前缘和露出的残沫。切换 **Entry**（入流）、**Separation**（分离）、**Wake crests**（尾波破碎）和 **Deposits**（回落与排水）时，在下一物理步清空旧尾迹。暂停时先恢复运行。
3. 对比 **Target Area**、**Filtered Area** 和 **Foam Weight**，分别检查目标覆盖率、纹理过滤后的面积和乘以泡层不透明度后的混合权重。**Orbital Flow** 显示不含平均漂流的 FFT 轨道速度，**Probes** 标出浮力探针及其采样水位。
4. **Wet Flow**（28）用颜色和亮度显示相对流动的方向和速度。**Wake Curl**（29）用橙蓝两色区分旋转方向。取消 **Wet transport** 可对照仅随平均漂流移动的尾迹，切换时会清空旧尾迹。

## 固定步长回放

在项目根目录运行以下 PowerShell 命令。需要 Godot 4.8 Forward+。首次打开项目时先让编辑器完成导入。

```powershell
$godot = 'D:\Godot_v4.8-stable\Godot_v4.8-stable_win64_console.exe'
$replay = @('--windowed', '--fixed-fps', '60', '--disable-vsync', '--script', 'res://demo/foam_replay.gd', '--')
foreach ($variant in 'full', 'drift', 'turn', 'stop', 'wake-only', 'no-contact', 'fallback', 'no-foam') {
    & $godot --resolution 1600x900 @replay stills $variant
}
foreach ($wind in 4, 10, 15, 20) {
    & $godot --resolution 1600x900 @replay compare full rowboat $wind
}
& $godot --resolution 1600x900 @replay movie full
& $godot --resolution 1600x900 @replay movie turn
& $godot --resolution 960x540 @replay stills reverse caravel
& $godot --resolution 1920x1080 @replay profile full
& $godot --windowed --fixed-fps 120 --disable-vsync --script res://demo/ship_camera_test.gd
& $godot --windowed --script res://demo/foam_coverage_test.gd
& $godot --windowed --disable-vsync --script res://demo/whitecap_test.gd
& $godot --windowed --disable-vsync --script res://demo/wake_decay_test.gd
& $godot --windowed --disable-vsync --script res://demo/foam_transport_test.gd
```

`compare` 将四种风速的结果分别写入 `build/foam/calibration/wind-NN/`（04、10、15、20）。对齐相同帧号即可比较。风向固定为 0°，相机以固定高度和角度跟随。水平拖曳维持 8 m/s 对地航速，升沉、俯仰和横摇仍随波浪响应。漂流和波面轨道运动会改变相对水速。脚本检查第 1200–1498 帧平均对地航速误差不超过 0.005 m/s，并在 `track.csv` 的 `ground_speed_mps` 列记录逐帧速度。

![小艇以 8 m/s 对地航速行驶，风速依次为 4、10、15、20 m/s](images/foam-sea-states.jpg)

第 1350 帧，回放时间 22.5 秒。建议先看航迹以外的开阔海面，再比较船尾两侧的泡沫带。风速从左到右、从上到下依次增加。

其余结果写入 `build/foam/shared/<方案>-<模式>/`。可选的第三个参数指定船型，支持 `rowboat`（默认）、`simple` 和 `caravel`，后两者会在目录名后追加船型。再次运行同一组合会覆盖同名文件。

- 对比 `full` 和 `drift` 可单独观察湿泡沫输运和船艉脱涡的作用。两者都保留平均漂流。
- `turn` 在第 120–480 帧按正弦曲线改变目标航向。`stop` 在第 240 帧将目标速度设为零，让船逐渐减速。两者均跳过直航截面统计。
- `reverse` 从静止开始以 −8 m/s 为目标速度倒车，相机和测量截面随航行方向翻转。
- `wake-only` 隐藏自然白沫。`no-contact` 关闭两项水线卷气。`fallback` 关闭局部三维流体以验证简化船型。`no-foam` 把泡沫强度设为零，仍显示水雾和飞沫。

| 模式 | 结果 |
|---|---|
| `stills` | 第 248、346、435、598 帧 PNG。第 598 帧读取交互图，最后暂停并逐项输出 `viewNN.png`，对应[海洋插件的视图编号](../addons/gre_ocean_system/README.zh-CN.md)。 |
| `movie` | 第 180–598 帧每两帧保存一张 JPEG，共 210 张。按 30 fps 播放为 7 秒。 |
| `compare` | 预热 20 秒后以 30 fps 输出 150 张 JPEG，另存第 1200、1350、1498 帧的 PNG。仅支持 `full rowboat`。 |
| `profile` | 跳过前 180 帧，随后统计 420 帧主视口 GPU 时间、物理及更新阶段的 GPU 时间戳间隔、设备内存用量。输出中位数和 P95。计时不截图、不读回贴图，各时间段不能直接相加。 |

每个方案固定初始海况、目标航速和相机轨迹。船仍由浮力求解器驱动。用 `track.csv` 对齐帧号、位置、垂向速度、俯仰、船体原点处由邻近探针估算的水面高度和最新查询年龄。异步查询和粒子并行累积会带来小幅差异，先核对航迹再比较画面。仅漂流对照与完整方案共用显存分配、波面采样和输出流程，计时差值只反映新模型的部分开销。

## 判读

直航截面沿航向平均 1 m，左右各取 8 m。宽度只统计覆盖率超过 0.25 的部分。向两侧摊开的薄沫可能低于阈值，因此还要看包含薄沫的覆盖率积分，以及覆盖率加权方差的平方根。截面只统计尾迹。异步查询和并行流体沉积会带来小幅波动，应对齐航迹并比较多次回放。

`ship_camera_test.gd` 以每秒 120 个渲染帧、60 个物理步检查跟拍。相邻物理步之间镜头应保持水平锁定，船驶过 600 米时不应瞬移，以 70 米半径在船头船尾之间切换两次后应保留尾迹。切到自由飞行时窗口重新跟随相机，飞远后超出窗口的尾迹仍会被清除。

`foam_transport_test.gd` 在间距 0.25 m 的 128² 平面网格上跨纹理接缝注入两股带剪切的外向流，分别以每秒 30、60、120 步运行输运 10 秒。每秒检查状态非负、有限，分别累加未过滤的表面残沫和活跃前缘。测试排除了生成、衰减和移动窗口边界损失。

`whitecap_test.gd` 在 10 m/s 风速、无船场景下更新四个 FFT 频段和两份泡沫历史。第 7–15 秒每秒读取一次自然泡沫的最终 mip。30/60/120 Hz 的平均总覆盖率和活跃前缘面积相对 60 Hz 的误差上限为 10%。还会验证无船时尾迹为零、相机跳转、关闭生成，以及冻结时间后释放交互网格前后的目标面积画面，以及频谱重建后静水无白沫。这段短时间内，60 Hz 的平均自然覆盖率为 0.61%，活跃前缘占海面 0.10%。

风速回归对每档风速单独运行 40 秒，固定种子、60 Hz、80 km 风区和 `whitecap_threshold = 0.33`。在 4、5、8、10、15、20 m/s 下，第 21–40 秒的平均自然覆盖率依次为 0.0012%、0.018%、0.332%、0.771%、2.057%、3.737%。总覆盖率和活跃前缘面积均须随风速递增，总覆盖率相对参考值的误差上限为 15%。这些数值供模型回归使用，统计整个自然白沫网格，排除船迹、视角和光照影响。

`wake_decay_test.gd` 在纹理接缝处单次注入泡沫，检查前缘按 0.55 秒时间常数指数衰减，验证波场为零、相机跳转、漂流、转向、来源重置、零生成，以及 1 秒和 8 秒残沫寿命的差异。

`foam_coverage_test.gd` 先验证独立强度、饱和、合并面积和纹理流速，再使用和海面相同的着色函数与默认贴图，在两种风向、21 档面积、三档活跃比例、13 档 LOD 上逐项检查 65,536 个采样。首尾值必须精确，平均面积和混合权重的绝对误差上限为 0.02。该测试不衡量画面亮度。更换纹理或修改混合权重时需要重新验证。
