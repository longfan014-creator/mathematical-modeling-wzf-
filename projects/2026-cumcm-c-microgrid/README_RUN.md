# C题程序与结果

完整解压本目录，在本目录执行：

```bash
python run.py
```

程序自动读取 `data/`，完成第一问、18种全年方案、168组日期参数试验、五份Excel导出、结果检验和18张图的绘制。全部产物在 `results/`，图表在 `results/figures/`；重复运行直接更新同名结果。无需填写路径，也不依赖原作者电脑的盘符。请勿在压缩包内直接运行。

验证环境为 Python 3.12.7。首次使用缺少依赖时，在本目录执行一次：

```bash
python -m pip install -r requirements.txt
```

完整计算需要数分钟到数十分钟，随电脑性能变化。终端会显示进度；`results/run_status.json` 中 `status` 为 `complete` 表示本次完整运行成功，`running` 或 `failed` 表示尚未完整完成，请勿将其视为完整新结果。

## 文件说明

| 路径 | 内容 |
|---|---|
| `run.py` | 唯一运行入口；不带参数执行全部计算 |
| `data/` | 原始附件1—4及附件5结果模板 |
| `src/data.py`、`src/forecast.py` | 读取数据、时间对齐与供需预测 |
| `src/model.py` | 线性规划与实际充放电模型 |
| `src/solver.py` | 四问、全年对照及参数试验 |
| `src/export.py`、`src/template_export.py` | 导出中间结果，再按原模板时间逐格填写最终工作簿 |
| `src/visualization.py` | 生成PDF、SVG和300dpi PNG图表 |
| `src/validation.py` | 核验供需、储电量、费用及工作簿 |
| `src/manifest.py`、`src/utils/` | 复现记录与绘图公共工具 |
| `src/paths.py` | 根据程序位置自动定位数据和结果 |
| `assets/fonts/` | 图表统一使用的中文字体及许可证 |

`results/result1.xlsx`、`result2.xlsx`、`result3.xlsx`、`result4-2.xlsx`、`result4-3.xlsx` 是五份题目结果表。其他CSV、压缩逐时数据、参数试验、图表和复现清单均由程序生成。工作簿中的调整购电量是最终合同总量；计划费按计划量结算。所有测量用于后十分钟，往返效率为0.9，第二至四问不固定日末6000 kWh。

若只需某一步，可选用 `python run.py check`、`solve`、`plot`、`export` 或 `validate`。`export` 使用已有完整求解结果重新填写原模板，并补算末尾十分钟；表格与论文统计时段的区别见 `Excel时间口径说明.md`。`smoke` 只做小规模检查，不代表完整运行；这些命令同样会更新对应结果，因此正常复现请直接使用 `python run.py`。运行不需要 LaTeX，论文源文件和已编译论文单独保存。
