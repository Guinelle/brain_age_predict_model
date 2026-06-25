# Brain Age Prediction Model

## 环境说明

本项目在以下环境中测试通过：

- Python 3.12.11
- pandas 3.0.3
- numpy 2.4.6
- scikit-learn 1.9.0
- xgboost 3.2.0

安装依赖：

```bash
pip install -r requirements.txt
```

## 文件结构

主程序：

```text
src/model.py
```

数据目录结构：

```text
data/
  resource/
    Train/
    Test/
  sample/
result/
```

比赛网址：

```text
https://bhe.med.wanfangdata.com.cn/
```

由于比赛数据和预测结果不能公开，仓库中仅保留 `data` 和 `result` 的目录框架，不包含真实数据文件和 `result/submission.csv`。请前往比赛网址下载数据后，再放入本项目对应目录。

运行前请将比赛数据放回以下位置：

```text
data/resource/Train/
data/resource/Test/
data/sample/submission_sample.csv
```

程序运行后会生成：

```text
result/submission.csv
```

## 运行方式

在项目根目录执行：

```bash
python ./src/model.py
```
