<div align="center">

# 📦 几何图形识别与包装盒四角标注系统

### Contour · Line Segment · Vanishing Point Fusion

一个基于 **OpenCV + PyQt5** 的可解释传统视觉竞赛原型。  
在复杂背景中检测药盒、烟盒等盒状包装，并稳定输出四个顺时针角点 **P1～P4**。

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![PyQt5](https://img.shields.io/badge/GUI-PyQt5-41CD52?style=flat-square&logo=qt&logoColor=white)
![Tests](https://img.shields.io/badge/tests-26%20passed-brightgreen?style=flat-square)
![Status](https://img.shields.io/badge/status-competition%20prototype-orange?style=flat-square)

</div>

---

## ✨ 项目简介

普通轮廓算法容易把木纹、包装文字和内部图案都识别成多边形；包装边缘一旦断裂，也很难形成完整闭合轮廓。

本项目没有把“检测到边缘”直接等同于“检测到目标”，而是让多种几何证据相互验证：

> **轮廓负责发现候选，直线负责补全结构，消失点负责验证透视，综合评分负责最终判断。**

算法融合了多分支预处理、外轮廓候选、LSD/Hough 直线、方向聚类、消失点/平行一致性、边缘支撑率、前景差异和多边形去重。无论中间轮廓包含多少点，每个正式结果都只输出稳定的四个角点。

## 🖼️ 运行效果

### 包装盒四角检测

![包装盒检测结果](output/08_packages_on_wood_result.png)

### 通用几何图形模式

![通用几何图形结果](output/01_all_shapes_result.png)

### 图片优先 GUI

![GUI 界面](output/gui_optimized_layout.png)

## 🚀 功能亮点

- 📦 检测药盒、烟盒等近似盒状外包装；
- 🔴🟢🔵 为每个目标绘制四个彩色角点；
- 🔢 从左上角开始，顺时针标记 `P1 → P2 → P3 → P4`；
- 🧭 使用消失点或平行关系辅助验证透视结构；
- 🧩 边缘不完全闭合时，仍可从方向直线构造候选四边形；
- 🌲 通过强滤波、线段过滤和多证据评分压制木纹与文字干扰；
- 🎯 使用多边形 IoU、中心距离和面积关系去除重复候选；
- 🖥️ 提供普通模式与完整可解释调试模式；
- 🔍 调试界面展示 15 个中间处理阶段及候选淘汰原因；
- 🖼️ 中文路径、空格路径和高分辨率图片均可正常处理；
- 🧰 保留原有通用几何图形识别功能；
- 🚫 不依赖深度学习模型，完全离线运行。

## 🧠 算法流程

```mermaid
flowchart TD
    A["输入图片"] --> B["等比例缩放与多分支预处理"]
    B --> C1["Canny / Otsu / 强平滑 / 颜色前景"]
    B --> C2["LSD 直线检测<br/>HoughLinesP 备用"]
    C1 --> D1["RETR_EXTERNAL 外轮廓候选"]
    C2 --> D2["短线过滤、降权与共线合并"]
    D2 --> E["方向聚类"]
    E --> F["消失点或平行一致性估计"]
    D1 --> G["轮廓四边形 / minAreaRect"]
    E --> H["两组方向线构造四边形"]
    G --> I["候选融合"]
    H --> I
    F --> I
    I --> J["边缘支撑与综合评分"]
    J --> K["多边形 IoU 去重"]
    K --> L["顺时针输出 P1～P4"]
```

### 多证据软评分

算法不会因为某一项指标稍弱就立刻删除真实目标，而是统一考虑：

| 证据 | 作用 |
|---|---|
| 面积 | 排除过小噪声和超大背景区域 |
| 实心度 | 衡量区域完整程度 |
| 矩形度 | 衡量轮廓与旋转外接矩形的接近程度 |
| 边缘支撑 | 检查四条候选边附近是否存在真实图像边缘 |
| 直线结构 | 判断是否存在两组合理的盒体边方向 |
| 消失点一致性 | 验证透视汇聚关系；正面目标使用平行一致性 |
| 角度与长宽比 | 排除明显不合理的四边形 |
| 前景差异 | 降低空背景矩形和柜门区域的评分 |
| 来源数量 | 多个预处理分支同时发现时提高可信度 |

## 🧭 检测模式

| 模式 | 说明 |
|---|---|
| `通用几何图形` | 识别三角形、矩形、正方形、五边形、六边形、圆形等 |
| `传统包装盒` | 强平滑 + 外轮廓 + 旋转矩形的基础包装算法 |
| `轮廓 + 消失点融合` | ⭐ 默认模式，融合轮廓、直线、边缘与透视证据 |
| `调试模式` | 展示完整中间图、候选评分和淘汰原因 |

## 🛠️ 安装与运行

### 1. 获取项目

```bash
git clone <your-repository-url>
cd "Geometric Shape Detection and Vertex Annotation System"
```

将 `<your-repository-url>` 替换为你的 GitHub 仓库地址。

### 2. 创建环境

推荐使用 Python 3.10 或 3.11：

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux / macOS：

```bash
source .venv/bin/activate
```

### 3. 安装依赖

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. 启动 GUI

```bash
python main.py
```

已验证环境：

- Python 3.10.18
- OpenCV 4.13.0
- NumPy 2.0.1
- PyQt5 5.15.11

## 🎮 使用方法

1. 点击 **上传图片**；
2. 保持默认的 **轮廓 + 消失点融合** 模式；
3. 点击 **开始识别**；
4. 在右侧查看四边形、P1～P4、中心点、编号和评分；
5. 使用 **专注预览** 收起参数面板，完整查看大图；
6. 需要分析算法时切换至 **调试模式**；
7. 点击 **保存结果** 导出原分辨率标注图。

高级参数窗口可以调整面积、线段长度、方向聚类、边缘支撑、综合评分、IoU 和调试绘制选项，参数调乱后可一键恢复推荐值。

## 🔬 调试模式

调试模式可以查看：

- 原图、灰度图、Canny、二值化；
- 强平滑边缘、颜色前景；
- 原始线段、过滤后线段、方向聚类；
- 消失点；
- 轮廓候选、直线四边形、融合候选；
- 去重结果和最终结果。

候选表会展示面积比例、实心度、矩形度、边缘支撑、直线结构、消失点一致性、角度评分、最终评分以及淘汰原因。

## 🧪 测试

运行全部自动测试：

```bash
python -m unittest discover -s tests -v
```

生成离线合成测试图：

```bash
python tests/generate_test_images.py
```

评估 `samples` 目录中的真实照片：

```bash
python tests/evaluate_real_samples.py
```

保存全部调试阶段：

```bash
python tests/evaluate_real_samples.py --debug
```

当前验证结果：

| 项目 | 结果 |
|---|---:|
| 自动测试 | ✅ 26 / 26 |
| 项目内真实照片 | ✅ 6 / 6 完成运行与视觉复核 |
| GUI 普通模式 | ✅ 通过 |
| GUI 调试模式 | ✅ 15 个阶段正常显示 |
| Python 编译检查 | ✅ 通过 |

## ⚙️ 推荐参数

| 参数 | 默认值 |
|---|---:|
| 最长处理边 | 1600 |
| 最小轮廓面积比例 | 0.5% |
| 最大轮廓面积比例 | 70% |
| 最小线段长度 | 图像短边的 4% |
| 方向聚类容差 | 12° |
| 最小边缘支撑 | 0.20 |
| 综合评分阈值 | 0.52 |
| 多边形 IoU 阈值 | 0.45 |
| 最大输出数量 | 5 |

## 📁 项目结构

```text
.
├─ main.py                         # 程序入口
├─ app/
│  ├─ main_window.py               # GUI、参数和后台检测
│  ├─ widgets.py                   # 等比例图片预览
│  └─ styles.py                    # 界面样式
├─ core/
│  ├─ detector.py                  # 四模式调度与结果绘制
│  ├─ fusion_detector.py           # 融合检测主流水线
│  ├─ line_detector.py             # LSD/Hough、过滤和共线合并
│  ├─ line_cluster.py              # 方向聚类
│  ├─ vanishing_point.py           # 消失点与平行方向估计
│  ├─ quad_builder.py              # 四边形生成与边缘支撑
│  ├─ candidate_fusion.py          # 候选融合与综合评分
│  ├─ candidate_deduplicator.py    # 多边形去重
│  ├─ package_detector.py          # 传统包装盒模式
│  └─ ...                          # 通用分类、预处理、图像读写
├─ utils/
│  └─ geometry.py                  # 几何计算工具
├─ tests/                          # 单元、集成和实拍评估
├─ samples/                        # 示例与真实照片
└─ output/                         # 代表性结果
```

## 🚗 与小车硬件的关系

本仓库的视觉算法与现有小车内部识别模块是**相互独立**的：

- 小车的实际环境感知依靠已经封装的相机、雷达和控制系统；
- 本项目没有参与小车当前的导航、识别或控制；
- 本仓库用于展示可解释的传统视觉算法思路；
- 若未来部署到小车，还需要完成视频流接入、实时优化、目标跟踪、坐标转换和传感器同步。

因此，本项目不把封装硬件的识别能力作为本算法的实验结果。

## 📌 项目定位

这是一个面向竞赛演示与教学研究的 **Proof of Concept（概念验证）**。

它证明了轮廓、直线和透视证据融合方案在有限样本上的可行性，但不代表已经达到工业部署水平。目前真实样本数量有限，尚未进行大规模人工标注数据集上的准确率、召回率和跨场景泛化评估。

## ⚠️ 已知限制

- 严重遮挡、强反光、极低对比度或包装边界完全缺失时可能漏检；
- 柜门和桌边等长直线偶尔会形成背景候选；
- 为优先保证主体包装不漏检，可能保留少量盒面局部框；
- 当前采用传统视觉方法，不具备深度学习检测器的语义泛化能力；
- 消失点只用于二维结构验证，没有相机内参时不恢复真实三维姿态；
- 实拍结果属于可行性和视觉检查，不是统计意义上的精度测试。

## 💡 后续方向

- [ ] 接入摄像头实时视频流；
- [ ] 增加跨帧目标跟踪与结果稳定；
- [ ] 支持 JSON / CSV 角点导出；
- [ ] 增加手动角点校正；
- [ ] 建立带真值标注的测试数据集；
- [ ] 与深度学习检测器组合，先定位包装再进行几何精修；
- [ ] 探索与小车相机、雷达数据的独立接口集成。

## 🤝 交流与研究

欢迎通过 Issue 提交特殊场景图片、参数改进建议、算法错误和传统视觉/深度学习融合方案。

如果将本项目用于研究或展示，请明确说明它是一个传统视觉概念验证原型，并保留其测试范围与已知限制。

---

<div align="center">

**⭐ 如果这个项目对你有帮助，欢迎点一个 Star！**

Made with OpenCV, geometry and a little bit of perspective.

</div>
