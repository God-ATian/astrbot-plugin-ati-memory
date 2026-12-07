# ATi Memory

给接入 QQ 的 AI 一副记性：按人记、分等级、带情绪，并同步进 [ATi Link](https://gitee.com/ata-is-not-serious/atilink-update) 的记忆星图。

零外部服务：不需要数据库、不需要向量库、不需要额外 API。只用标准库；有 aiohttp 就走 aiohttp。

## 它做什么

- **按人记**：每条记忆带说话人的 QQ 号（本机场景记作「本地」），不会把 A 的事喂给 B
- **分等级**：身份/偏好 9-8、计划 6、事件 5、闲聊不记；等级影响召回权重和保留时长
- **带情绪**：自动识别开心 / 难过 / 累 / 烦 / 生气 / 焦虑 / 关心，写进记忆条
- **先总结再入库**：星图里显示的是「母亲九月十日生日，喜欢兰花」这种要点，不是原话
- **只记有价值的**：提问、调试闲话、口号、心情流水账一律不收
- **双向同步**：实时推给同机的 ATi Link；ATi Link 里手动加的记忆也能被 QQ 侧回忆；星图里删掉的不再进上下文
- **断线不丢**：ATi Link 没开时先排队，恢复后自动补推

## 安装

1. 把 `astrbot_plugin_ati_memory` 整个文件夹放进 AstrBot 的 `data/plugins/`
2. 重启 AstrBot（或面板里 reload）
3. 群里发 `/atimem stats` 看状态

## 配置

| 项 | 默认 | 说明 |
|---|---|---|
| enabled | true | 总开关 |
| allow_users | [] | 只收这些 QQ 号（留空 = 所有人） |
| deny_users | [] | 忽略这些 QQ 号 |
| min_len / max_len | 6 / 200 | 字数范围 |
| enable_recall | true | 是否把记忆喂回模型 |
| recall_top_k | 4 | 每次最多带几条 |
| recall_max_chars | 240 | 片段总字数上限 |
| recall_min_score | 0.06 | 相关度阈值 |
| recall_header | 空 | 记忆块标题，留空用默认 |
| push_to_atilink | true | 实时推给 ATi Link |
| atilink_url / atilink_token | 空 | 留空自动探测本机 ATi Link |
| recall_from_atilink | true | 也读 ATi Link 星图里的记忆 |
| atilink_memory_file | 空 | 非标准安装路径时手填 memory.jsonl |
| llm_review | true | 候选记忆交给 ATi Link 的模型再审一次（失败自动退回本地规则） |
| semantic / semantic_weight | true / 0.7 | 用 ATi Link 的 bge 向量做混合打分 |


## 存记忆的标准

**丢弃**：短于 4 字 / 纯语气词 / 纯符号 / 提问（除非带「记住」）/ 调试话题 / 只有情绪的句子

**记录并按等级排序**：

| 等级 | 类型 | 例子 |
|---|---|---|
| 9 | 身份 | 生日、名字、住哪、过敏、公司、学校 |
| 8 | 偏好 / 明确要求 | 喜欢、讨厌、怕；「记住我不吃香菜」 |
| 6 | 计划 / 截止 | 下周三要交设计稿 |
| 5 | 事件 / 关系 / 所有物 | 面试、搬家、看病；室友、养了只猫叫团子 |
| 4 | 进行中的事 | 在学吉他、准备考研 |
| 3 | 低价值事实 | 今天开会开到九点，累死了 |

等级只影响召回权重和保留时长，**不决定要不要记**。

## 命令

```
/atimem stats    本地条数、最近时间、收集范围、ATi Link 连接状态
/atimem list     最近 10 条记忆点（ATi Link 不在时读本机）
/atimem help     帮助
```

## 记忆长什么样

```json
{"id":"a1b2c3","text":"母亲九月十日生日，喜欢兰花","ts":1796000000,
 "uid":"10001","target":"10001","level":9,"feeling":"开心",
 "src":"ati_memory"}
```

## 数据与隐私

- 记忆只写在本机 `data/memory.jsonl`，不上传任何服务器
- 推给 ATi Link 只走 `127.0.0.1`，用本机面板 token
- 删掉 ATi Link 里的记忆会写墓碑，插件不会再把它们塞回上下文

## 变更记录

见 [CHANGELOG.md](CHANGELOG.md)。

## 许可

MIT
