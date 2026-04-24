# 网站爬取器 V2 (Web Crawler V2)

指定网站自动化工具，集成验证码 OCR 识别与自动点击。

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![C++](https://img.shields.io/badge/C%2B%2B-17-blue)

> **注意**: 本项目为学习示例。请勿用于未经授权的自动化或攻击行为。

## 功能

- 目标网页请求与解析（BeautifulSoup）
- 验证码图片下载与 OCR 识别（PyTorch 神经网络）
- 自动点击（pyautogui 或 Type_plus.exe）
- 前端 HTML 表单（URL / 用户名 / 密码 / User-Agent 收集）

## 项目结构

```
├── 前端.html              # 简易前端表单
├── import_requests.py     # 核心爬取脚本
├── neural_network.py      # PyTorch OCR 模型
├── Type_plus.cpp          # Windows 点击器 (C++)
├── 生成训练用验证码.cpp     # 验证码样本生成器 (C++)
└── requirements.txt       # Python 依赖
```

## 安装

```bash
pip install -r requirements.txt
# PyTorch 需单独安装，参考 https://pytorch.org
```

## 运行

```bash
python import_requests.py --url https://example.com --click-times 1
```

## 安全提示

- 处理用户名 / 密码时请确保合法合规
- 仅用于授权范围内的自动化操作
- 保护凭据安全

## 许可证

MIT License


## Related Projects

| Project | Description |
|---------|-------------|
| [paper-search-tool](https://github.com/RomanCohort/paper-search-tool) | AI 论文搜索与整理工具 |
| [ai-desktop-pet](https://github.com/RomanCohort/ai-desktop-pet) | AI 桌面宠物 |
| [web-crawler-v2](https://github.com/RomanCohort/web-crawler-v2) | 网站爬取器 |
| [berlin-tank-commander](https://github.com/RomanCohort/berlin-tank-commander) | 柏林车长文字冒险 |
| [bioease](https://github.com/RomanCohort/bioease) | 生物信息学分析 |
| [IGEM-sama](https://github.com/RomanCohort/IGEM-sama) | IGEM AI 虚拟主播 |
| [ppt-agent](https://github.com/RomanCohort/ppt-agent) | PPT 草稿生成器 |

