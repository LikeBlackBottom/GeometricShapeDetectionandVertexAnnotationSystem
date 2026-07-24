# 输出目录

GUI 可以把识别结果保存到任意可写路径。

- `01_all_shapes_result.png`：通用几何图形模式代表结果。
- `08_packages_on_wood_result.png`：传统包装场景代表结果。
- `real_samples/*_fusion_result.jpg`：6 张用户实拍照片的融合检测结果。
- 使用 `python tests/evaluate_real_samples.py --debug` 时，`real_samples` 还会写入各处理中间阶段。

输出图片不是程序运行依赖，可随时由评估脚本重新生成。

