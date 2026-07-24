# 示例与实拍图片

`samples` 根目录保存用户提供的真实药盒、烟盒照片。运行：

```powershell
python tests/evaluate_real_samples.py
```

程序会评估全部根目录 JPG，并将结果写到 `output/real_samples`。

运行 `python tests/generate_test_images.py` 会在 `samples/generated` 生成离线合成测试图，覆盖标准几何图形、旋转矩形、噪声、边界目标、空白场景，以及含木纹、文字和内部图案的包装盒场景。

