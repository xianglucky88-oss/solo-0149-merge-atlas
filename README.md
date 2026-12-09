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

## 显式标记模式

`fit(..., explicit=True)` 训练的词表只把 `⟦…⟧` 标出的片段识别为保留标记；普通文字里的同名拼写按实际字节参与合并学习和编码。普通文字用 `\` 转义协议符号（`\\`、`\⟦`、`\⟧`）。一个标记节内可写多个紧邻标记，按最长匹配各自保有身份。未闭合、空节、未知拼写、游离 `⟧` 或非法转义都会使整条输入报错。`decode` 产出带转义和标记节的文本，可被同一词表直接编码回去；词元跨度始终回查原始输入的 UTF-8 字节区间。模式随 `save`/`load` 保存与恢复，未启用的词表行为不变。

```python
from mergeatlas import CorpusEntry, decode, encode, fit
from mergeatlas.token_ids import ids_for

lexicon = fit([CorpusEntry("海风 ⟦[END]⟧", 3)], 8, markers=("[END]",), explicit=True)
spans = encode("引用 [END] ⟦[END]⟧", lexicon)
assert ids_for(spans).count(257) == 1  # 只有标记节产生控制词元
assert decode(ids_for(spans), lexicon) == "引用 [END] ⟦[END]⟧"
```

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
| 词表差异 | `python3 -B -m examples compare` | 同长度的两个词表也可定位到重编码文本 |
| 显式标记 | `python3 -B -m examples marked` | 只有 ⟦…⟧ 标出的片段产生保留词元 |

[项目规格](PROJECT_SPEC.md)
