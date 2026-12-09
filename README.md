# Merge Atlas

语料按权重统计邻接字节对，按规则训练、保存并加载词表，保留字节偏移和保留标记，通过序列预算批处理供模型调用。

面向训练和推理工程师，提供小规模语料的字节级词表训练和可重放编码。保留标记按最长匹配处理，普通段落在空白类别变化处断开。ID 0–255 是字节，256 专供批填充，标记 ID 先于学习到的合并 ID。

## Python API

```python
from mergeatlas import CorpusEntry, fit, pack
from mergeatlas import PreferenceSample, pack_preferences

lexicon = fit([CorpusEntry("海风 海风", 3)], 8, markers=("[END]",))
rows = pack(["海风[END]", "海"], lexicon, 12)
print(rows[0].ids, rows[0].offsets)

# 偏好训练：每条样本 = 提示 + 两份非空回答。两份回答在同一行内独立编号、
# 独立可见、独立计分；提示内词元与字节范围完全相同的公共前缀只占一份位置。
model = fit([], 0, markers=("<s>",))
batch = pack_preferences(
    [PreferenceSample("ab", "cd", "ce")], model, width=16, start="<s>"
)
row = batch.rows[0]
print(row.ids[:7])          # (257, 97, 98, 99, 100, 99, 101)
print(row.slots[6].visible)  # ((0, 3), (5, 7))：第二路看不到第一路私有回答
print(batch.score_targets)  # 每个计分目标带 sample/answer/回答字节范围
print(batch.row_count)      # 容纳整批所需的最少行数（精确组批）
```

`pack_preferences(samples, lexicon, width, start)` 的契约：

- `start` 是训练方指定的起始词元，可传词表中已注册的保留标记文本（如 `"<s>"`）或整数 ID；填充 ID `256` 不能用作起始词元。每个样本块行首各放一个起始词元，两路共享，且每路都从它开始独立编号（`RouteLayout.logical_to_physical`）。
- 样本内两路编码的公共前缀中，只有“词元 ID 与字节范围均相同且完全落在提示字节内”的部分物理共享一份；其余词元分别占位。跨提示/回答边界的词元归回答计分，`ScoreTarget.byte_start/byte_end` 已裁剪为该词元覆盖的回答字节区间。
- 每个位置可经 `row.slots[p].visible`（半开物理区间）、`visible_positions(row, p)` 或 `attention_mask(row)` 查询本路因果可见范围；填充位 `PAD=256` 不参与读取或计分。
- 样本块不可拆分，按调用方给定 `width` 做精确 bin packing，`batch.row_count` 为最少行数，`batch.placement` 给出每行样本。任一样本单独超过行宽时，错误信息列出该样本（索引与 `sample_id`）并拒绝整批。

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
| 偏好双回答组批 | `python3 -B -m examples preference` | 同行了两路独立编号/可见/计分，公共提示只占一份，最少行数与越界拒绝 |
| 词表差异 | `python3 -B -m examples compare` | 同长度的两个词表也可定位到重编码文本 |

[项目规格](PROJECT_SPEC.md)
