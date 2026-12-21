# 配准候选转双 GMM 与共识筛选输入

adapter.py 是独立脚本，输入为原始扫描以及四份新配准候选。它只从原始扫描文件读取观测坐标，从注册包读取候选坐标和可选的注册扫描。候选编号、输入文件名、场景名、完整参考和其他方法均不参与参数选择。最后两项不作为输入。

在项目根目录运行。请将 BUNDLE 和 NEW_INPUT 改为本次候选包和新目标文件。输出路径必须尚未创建。

    BUNDLE=tmp/regenerate_20261215/adapter/check/bundle.npz
    NEW_INPUT=tmp/regenerate_20261215/check2/inputs/synthetic_cow.npz
    export PYTHONPATH="/path/to/optional/dependencies:$PYTHONPATH"
    /opt/homebrew/bin/python3.14 -B output/新视角补全实验_20261215/code/adapter.py output/点云质量优化_20261215/inputs/synthetic_cow.npz "$BUNDLE" "$NEW_INPUT"
    /opt/homebrew/bin/python3.14 -B output/曲面补全验证_20261215/code/rebuild.py --inputs "$NEW_INPUT" --out tmp/regenerate_20261215/check2/clouds --workers 1

- 第一个文件支持原始扫描的 float64 .npy、.npz 中的 obs 或 .ply。ASCII PLY 保留原文本双精度。
- 第二个文件为 bundle.npz，42、43、44、45 分别对应 source、43、44、45 的 target_pcd_xyz，各有 163,840 行。注册扫描可用 source_pcd_xyz 或 obs 键，也可单独传入 --reg 文件.npy。没有提供时退回原始扫描拟合并在 JSON 留档。若使用该退路，细小坐标误差仍可能影响 GMM 和掩码。第二个位置也支持直接指定包含 registration_source、registration_43、registration_44、registration_45 四个目录的根目录，自动从各目录读取 aligned.npz。
- 输出 .npz 共 11 个字段，另有同名 JSON 记录坐标哈希、版本、数量和拟合迭代数。只把 .npz 放入后续输入目录即可。脚本检查输入坐标完整性和各角色的注册扫描一致性，同时拒绝四路坐标重复。--archive-check 只用于独立核查历史主路 GMM，新图生成时不用这一选项。
- 本地测试使用 Python 3.14、NumPy 2.5.3、SciPy 1.18.1、scikit-learn 1.9.1、threadpoolctl 3.7.0。其他科学计算环境可运行 adapter.py，建议优先沿用实测环境，并检查是否出现不收敛或采样差异。脚本无需 GPU、fpsample 或 plyfile。下一步 rebuild.py 另需本机编译的 fps.so。
- 逻辑来源与哈希记录在 source_manifest.json。主路与各备选路分别使用另外三路拟合 64 分量全协方差形状 GMM，按注册扫描拟合观测 GMM。原始扫描单独参与自适应观测掩码和共识筛选。沿用默认参数、连片筛选与跨候选回补。assemble_source.py 和 cli.py.in 用于从旧文件重建此独立脚本，无需分发或在服务器执行。

## Cow 复核

从 04 归档提取对应的 registration_source/aligned.npz，按 delivery_manifest.json 核验文件哈希。主候选与冻结输入逐坐标一致。原始观测与注册扫描最大坐标差为 2.82×10⁻⁸。按上述 5 键 bundle 方式重新拟合四对双 GMM，耗时约 19 秒。双 GMM 计算后主路通过掩码和共识的点为 75,650。连片筛选后共 8,046 点，其中 707 点来自其余三个候选，扩展池共 63,241 点。

输出 11 个字段各自与冻结的 synthetic_cow.npz 逐元素完全一致，见同目录 match.json。完整执行曲面重建后，native.ply 与 eval16384.ply 均与 12 月 15 日曲面补全验证版逐字节一致，见同目录 rebuild_match.json。这是冻结候选的程序复核，新视角的结果仍需独立评估。
