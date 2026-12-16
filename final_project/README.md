# NumPy OpenCLIP ViT-B-32 双向检索

[实验报告与答辩](REPORT.md) · [参考检查](results/check.txt) · [切块实验](results/experiment.txt) · [本地展示](show.html)

使用课程微调权重推理，无训练步骤。保留原预处理、排序和测试。模型只用基础 NumPy、Python 标准库，图像读写用 Pillow。

## 运行
仓库不分发模型和课程数据。将原始包内层的 openclip.npz 和 demo_data 整个目录复制到 test.py 旁。保留已有的 images、cases.json、reference.npz，包中缺少重建所需的 demo_data/data.csv。使用 Python 3.11，在项目目录打开 PowerShell。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test.py --check
.\.venv\Scripts\python.exe test.py --interactive --output local_demo
```

依次输入以下内容。第一行返回图片路径，查看 local_demo/text/01.jpg。第二行返回图注和标题。最后退出。同方向导出会覆盖上一条。

```text
a giant panda
demo_data/images/n24_013f8125-c120-525a-89c1-e12d6ae07bc6.jpg
q
```

## 练习顺序
用原框架逐题练习，先写预期形状再对照实现。B 是批量大小，L 是序列长度，D 是特征维数。前六题都在 image_encoder.py。

|题号与空数|位置|实现与检查|
|---|---|---|
|01 · 3|patchify|拆为 [B,3,7,32,7,32]，把两条 7 的轴提到通道前，再展平。第二块来自最上面 32 行的第 32 到 63 列，从 0 起算。|
|02 · 2|split_heads|D 拆成头数和 64，把头数移到 L 前。图像 [B,12,50,64]，文本 [B,8,77,64]。|
|03 · 11|MultiHeadAttention|投影后切 Q、K、V。每头计算 QKᵀ/8，按需掩码。每行减最大值、取指数、除以行和。乘 V 后合头并投影。|
|04 · 8|TransformerBlock|先加 Attention(LN(x))，再用更新的 x 加 MLP(LN(x))。MLP 维度 D→4D→D。|
|05 · 3|embed|3072→768，前插 CLS，加位置向量。长度从 49 变为 50。|
|06 · 7|ImageEncoder|预归一化，12 层全可见注意力，取 CLS，后归一化，投影至 512，按行做 L2 归一化。|
|07 · 4|text_encoder.py|BPE 得到 [B,77]，查词表加位置，运行 12 层因果注意力，逐行取第一个 49407 对应向量并投影。|
|08 · 1|clip.py|I @ T.T 生成 [N,M]。跟踪 test.py 的 [:,0] 与 [0] 如何取列和行。|
|09 · 6|clip.py|相似度乘 exp(logit_scale)。对矩阵和转置分别逐行减最大值，算 log(指数和) 减对角项。先平均样本再平均方向。|

## 复现实验
图像、文本特征相对参考的最大绝对误差分别为 4.13×10⁻⁷、2.76×10⁻⁷。测试使用 rtol=5e-4 和 atol=5e-5。双向损失约 0.00001292，指定案例两个方向各 5/5。

运行 `.\.venv\Scripts\python.exe experiment.py`。脚本临时替换切块操作，在 finally 中恢复。熊猫图直接 reshape 后向量最大分量偏差约 0.204。原测试只检查损失非负且有限，脚本另用非对称小矩阵核对公式。

根目录 data.csv 只有源记录。全库还需要上级 datasets/sources.csv、原图和 openclip_teacher/runs/current/gallery.npz。未测两万条数据的准确率。
