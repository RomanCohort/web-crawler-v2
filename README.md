项目说明（简要）

此工作区包含一个用于演示的「指定网站连点器」示例：

主要文件：
- 前端.html：简易前端示例（表单收集 URL、用户名、密码、User-Agent）。
- 生成训练用验证码.cpp：用于生成训练 OCR 的验证码样本（示例程序）。
- import_requests.py：改进后的脚本，用于请求目标页面、查找验证码图片、下载并尝试用模型预测，最后支持自动点击（pyautogui 或 Type_plus.exe）。
- neural_network.py：PyTorch 示例模型，用于训练/评估/预测的接口（需要自己提供 DataLoader 以及训练样本）。
- Type_plus.cpp：Windows 下的简单点击器示例，封装了 clicker 函数并提供 main 演示。

快速运行：
1) 安装 Python 依赖（推荐使用虚拟环境）：
   pip install -r requirements.txt
   # 若要使用模型预测，请按你的系统安装 torch：参考 https://pytorch.org

2) 运行示例脚本（只做页面解析与降级逻辑，不会自动点击除非你安装 pyautogui 或提供 Type_plus.exe）：
   python import_requests.py --url https://example.com --click-times 1

注意与安全：
- 本项目为学习示例。请勿用于未经授权的自动化或攻击行为。
- 处理用户名/密码或自动登录时请确保合法合规并保护凭据安全。
