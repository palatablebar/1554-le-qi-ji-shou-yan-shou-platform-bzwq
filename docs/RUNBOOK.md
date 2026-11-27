# CONSIGNMENT运行手册

更换班次或复算派单时使用。先确认 `/health` 返回 `ok`，再检查以下入口和凭证中的 `run_id`。

| 文档或路由 | 用途 |
|---|---|
| `sample_data/consignment_notes_sample.json` | 同时提供拟合、校准、回放和当班的样例 |
| `GET /api/instrumentdesk/overview` | 默认额度和样例处置 |
| `POST /api/instrumentdesk/run` | 用 `capacity` 和 `strategy` 调整派单，也可同时提供 `records` 与 `as_of` |
| `GET /api/instrumentdesk/stages/<环节>` | 样例的分环节核对，可传相同额度、策略 |

导入 JSON 对象时 `records` 为 1–2500 条单据，`as_of` 为整数工日；默认第 96 日。额度接受 1–60，策略接受 `balanced` 或 `focus`。入站异常保留于第一环节。整批缺少成熟窗口时响应 422 并给出原因。

```sh
docker compose exec -T app python -m instrumentdesk.entry evaluate --input sample_data/consignment_notes_sample.json --capacity 9
```

在网页筛选单号、作业区、原因或供证门店，点击结果中的单号查看完整字段、新店借证留一明细与琴台工位去向。下载 JSON 可检视结果、对照原始资料摘要和模型特征版本。

### 新店借证核对

门店分组环节（`shop_mix`）的「新店借证」表列出每张新店当班琴的供证门店、供证店数、借证估计和留一检验结论。点开单号可在单据详情查看逐店留一的校准方式、校准/阳性实绩、留一估计与是否跨线：

- `BORROW_STABLE`：撤去任一供证店结论均不跨线且校准保持双类，正常进入派单；
- `BORROW_RISK_FLIPS`：撤店后二验结论跨线，转人工判读；
- `BORROW_CALIBRATION_SINGLE_CLASS`：撤店后校准只剩一类实绩，转人工判读；
- `BORROW_NO_COVERAGE`：没有量测覆盖的供证店，转人工判读。

转人工与暂停的琴不占工位，工位余额仍满足「已用 + 结余 = 本班额度」。
