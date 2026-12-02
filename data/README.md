# 数据下载：OULAD

OULAD（Open University Learning Analytics Dataset）是公开的 MOOC 学习行为数据集。

## 下载步骤

1. 打开项目页：https://analyse.kmi.open.ac.uk/open_dataset
2. 找到 "Open University Learning Analytics Dataset (OULAD)"，下载 zip 压缩包；
3. 解压后，把以下 CSV 文件放进本目录（`data/`）：

```
studentInfo.csv
studentVle.csv
studentAssessment.csv
assessments.csv
vle.csv
```

> 如果压缩包里有 `studentVle.csv` 分卷或不同命名，以解压出来的实际文件名为准，
> 保证上面 5 个文件名存在即可。若文件名不同，去 `src/data_loader.py` 的
> `REQUIRED_FILES` 里改一下对应名字。

## 数据说明（简版）

| 文件 | 内容 |
|---|---|
| studentInfo.csv | 学生人口特征 + 最终结果（Pass/Fail/Withdrawn...） |
| studentVle.csv | 每个学生每天在各类页面的点击量 |
| vle.csv | 页面 ID 对应的活动类型（论坛、内容页…） |
| assessments.csv | 作业信息 + 截止日期 |
| studentAssessment.csv | 学生每次作业的提交日期与得分 |
