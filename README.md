# Merge Atlas

语料按权重统计邻接字节对，按规则训练、保存并加载词表，保留字节偏移和保留标记，通过序列预算批处理供模型调用。

面向训练和推理工程师，提供小规模语料的字节级词表训练和可重放编码。保留标记按最长匹配处理，普通段落在空白类别变化处断开。ID 0–255 是字节，256 专供批填充，标记 ID 先于学习到的合并 ID。

## Python API

```python
from mergeatlas import CorpusEntry, fit, pack

lexicon = fit([CorpusEntry("海风 海风", 3)], 8, markers=("[END]",))
rows = pack(["海风[END]", "海"], lexicon, 12)
print(rows[0].ids, rows[0].offsets)
```

## 标注校准的多切法抽样组批

同一词表允许同一文本存在多种完整分词，而确定性的 `encode`/`pack` 只重放 BPE
合并顺序给出的一种切法，宽度不足时还会截断。新增的标注校准路径枚举行宽内
**所有**完整切法（尊重空白类别分段与最长保留标记），按标注相对权重加权抽样：

```python
from mergeatlas import Annotation, calibrate, calibrated_pack

# 标注：文本“海风”采用 海(260)|风(261) 切法，行宽 4，相对权重 5
annotations = [Annotation("海风", (260, 261), width=4, weight=5)]
calibration = calibrate(annotations, lexicon)

rows = calibrated_pack(["海风[END]", "海风", "abc"], lexicon, 5,
                       calibration=calibration, seed=7)
for row in rows:
    if row.ok:
        print(row.ids, row.mask, row.offsets, row.boundaries,
              row.source, round(row.probability, 3))
    else:
        print("无法组批:", row.text, "需要至少", row.required, "个 token")
```

- 每条成功行都完整还原原文（`decode(actual_ids(row), lexicon) == text`），
  `offsets` 是相对原始 UTF-8 的字节范围，填充位为 `None`，`mask` 即填充标识；
  `boundaries` 给出各强制分段结束的 token 位置，标记始终保持原子 ID。
- 权重模型为 `抽样权重 = 1 + Σ 标注权重 × 片段模式出现次数`。受标注支持的切法
  概率随权重单调上升；所有符合行宽的切法都保留正的基础权重，因此仍可能被抽到。
- 标注按 `(片段字节, token 序列)` 登记，同一片段出现在未标注文本中时偏好
  同样生效（例如标注 `ab` 的字节切分后，未标注的 `abab` 也会倾斜）。
- 行宽内只有一种完整切法时直接返回（`source='unique'`，概率 1）；没有任何
  完整切法能容纳时返回 `UnbatchableRow`（`ok=False`、`required` 为最短 token
  数），绝不截断；也可用 `on_unbatchable='raise'` 改为抛出 `BatchTooLongError`。
- 传入 `rng=random.Random(seed)` 可复现抽样；`candidate_distribution(...)` 返回
  每个候选的精确权重与概率。`pack(..., annotations=...)` 也可直接走校准路径，
  不传标注时原确定性 `pack` 行为完全不变。

运行 `python3 -B -m examples calibrate` 可查看覆盖上述契约的完整示例。

## Linux 运行方式

需要 Python 3.11.2，依赖均来自标准库。从仓库根目录运行以下命令，编译源码并运行全部示例。

```sh
python3 -m compileall -q mergeatlas examples
python3 -B -m examples
```

也可使用 Docker。构建阶段核对 Python 版本并编译包，默认命令运行全部示例。

```sh
docker build -t mergeatlas .
docker run --rm --network none mergeatlas
```

| 场景 | 独立运行 | 预期结果 |
| --- | --- | --- |
| 训练词表 | `python3 -B -m examples train` | 重复字节可逐级合并且可还原 |
| 加权邻接 | `python3 -B -m examples weighted` | 训练首个合并由总权重决定 |
| 稳定同频排序 | `python3 -B -m examples tie` | 同一语料多次训练字节一致 |
| 保留分段边界 | `python3 -B -m examples boundary` | 输出展示独立空格和各侧词元 |
| 多字节偏移 | `python3 -B -m examples unicode` | 词元跨度拼回完整 UTF-8 |
| 最长标记 | `python3 -B -m examples reserved` | 长匹配占用原跨度并保持稳定 ID |
| 词表往返 | `python3 -B -m examples artifact` | 加载保留精确的规则和标记 |
| 有界长度 | `python3 -B -m examples truncate` | 保留片段可独立解码 |
| 输入张量行 | `python3 -B -m examples batch` | 填充掩码与跨度保留原序 |
| 标注校准抽样组批 | `python3 -B -m examples calibrate` | 权重倾斜、片段迁移、唯一切法与无法组批均符合契约 |
| 词表差异 | `python3 -B -m examples compare` | 同长度的两个词表也可定位到重编码文本 |

[项目规格](PROJECT_SPEC.md)
