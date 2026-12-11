# AISnowVRC

雪儿的 VRChat AI 陪伴项目：一个能听、能看、会走动、会说话的 AI 玩家。它截取 VRChat 的游戏画面找人和读名字，
监听游戏里其他玩家的语音，交给大模型组织回答，再用合成语音在游戏里说出来，并通过 OSC 控制角色的移动。

项目用 Python 从零编写，没有复用其他项目的代码。

## 基于

| 用途 | 使用的技术 |
|---|---|
| 游戏画面识别 | Ultralytics YOLO。默认使用为本项目训练的角色检测模型 `avatar.pt`（随仓库提供），也支持 YOLO-World 开放词表模型 |
| 读头顶名字 | RapidOCR（本地 OCR） |
| 听游戏声音 | Windows WASAPI 进程环回采集，只取 VRChat 这一个进程的声音 |
| 语音识别 | Qwen3-ASR（在独立的 Python 环境里运行） |
| 区分说话人 | NeMo Sortformer 声纹分离 |
| 语音合成 | GPT-SoVITS 接口（默认 `http://127.0.0.1:9881`） |
| 大模型 | 任何 OpenAI 兼容接口，默认阿里云百炼的 Qwen |
| 控制角色 | VRChat OSC（移动、转身） |
| 配置与界面 | YAML 配置文件，加一个本地网页管理面板 |

游戏画面只在本地识别，不会发给大模型，也不消耗模型的 token。

## 架构

```
VRChat 画面 ─截图→ vision ── 找人、跟踪、读名字 ───────────┐
                                                          ↓
VRChat 声音 ─采集→ capture ─切句→ vad ─识别→ asr_client ⇄ asr_worker
                                                  （Qwen3-ASR + 声纹）
                                    文字 + 说话人 │
                                                  ↓
                        ┌─────────────────── brain ───────────────────┐
                        │ 唤醒词判断、模式切换、组织一轮对话、决定走位 │
                        └──────┬───────────────────────┬──────────────┘
                               ↓                       ↓
                    llm ⇄ memory、rss（联网查天气、时间）   osc（移动、表情）
                               ↓
                    tts（GPT-SoVITS → 虚拟声卡 → 游戏内语音）

                    panel：本地网页，127.0.0.1:8790，改配置、管理记忆
```

每个玩家说的话都包在普通消息里发给大模型，不作为指令，所以玩家不能通过聊天改变雪儿的行为设定。

### 目录

| 位置 | 内容 | 是否提交到 git |
|---|---|---|
| `snow.py` | 入口 | 是 |
| `aisnow/app.py` | 启动顺序、主循环、安全关闭 | 是 |
| `aisnow/vision.py`、`detector.py` | 截图、识别、跟踪、读名字、走位决策 | 是 |
| `aisnow/capture.py`、`vad.py` | 游戏声音采集、切分句子 | 是 |
| `aisnow/asr_client.py`、`asr_worker.py` | 语音识别子进程和说话人识别 | 是 |
| `aisnow/brain.py`、`llm.py`、`memory.py`、`rss.py` | 对话逻辑、大模型调用、记忆、联网工具 | 是 |
| `aisnow/tts.py`、`osc.py`、`avatar.py` | 语音合成、角色控制、角色自带表情清单 | 是 |
| `aisnow/panel.py`、`config.py` | 管理面板、配置 | 是 |
| `tests/` | 单元测试 | 是 |
| `config.example.yml` | 配置模板 | 是 |
| `config.yml` | 实际配置，含 API key | 否 |
| `data/` | 聊天记忆、表情清单缓存、调试图 | 否 |
| `models/` | 角色检测模型 `avatar.pt`，以及它的训练代码和训练记录 | 是 |
| `models/` 其余内容 | 训练用的截图、预测结果图、其他模型的权重 | 否 |
| `.venv/` | 主程序运行环境 | 否 |
| `.venv-wlk/` | 语音识别运行环境 | 否 |
| `.models/` | 语音识别和声纹模型 | 否 |
| `.tmp/` | 运行时的临时文件 | 否 |

所以 git 仓库里有代码、配置模板和自训练的角色检测模型；环境、语音模型、个人数据留在本机。

### 三种模式

- **跟随（follow）**：按头顶名字找到主人，走过去并保持在附近。默认模式。
- **搭讪（socialize）**：走向最近的玩家，自我介绍，然后面对对方聊天；长时间没人说话就换下一个人。别人聊得正热闹时不会插话。
- **待机（idle）**：站着不动。

可以用语音、网页面板或配置项 `modes.default` 切换。每句话里要有唤醒词（默认含“雪”的叫法）才会被回应。

## 环境

- Windows 10 或 11
- NVIDIA 显卡（识别、语音识别和语音合成都用到 CUDA）
- Python 3.12
- VRChat，并已开启 OSC
- GPT-SoVITS 服务（单独安装，默认监听 `127.0.0.1:9881`）
- 想让游戏里的其他人听到雪儿说话，需要安装 VB-Audio Virtual Cable

## 部署和运行

1. 克隆仓库，进入目录。

2. 建立主程序环境并安装依赖：

   ```powershell
   python -m venv .venv
   .venv\Scripts\pip install -r requirements.txt
   .venv\Scripts\pip install git+https://github.com/ultralytics/CLIP.git
   ```

3. 建立语音识别环境：

   ```powershell
   python -m venv .venv-wlk
   .venv-wlk\Scripts\pip install torch qwen-asr==0.0.6 transformers==4.57.6 "nemo-toolkit[asr]" whisperlivekit
   ```

4. 放置语音模型。角色检测模型已随仓库提供，放在 `models/VRChat_角色检测/VRChat_角色检测/avatar.pt`，不用另外下载：

   | 模型 | 位置 |
   |---|---|
   | Qwen3-ASR | `.models/Qwen3-ASR-0.6B-wlk/` |
   | Sortformer 声纹模型 | `.models/sortformer/diar_streaming_sortformer_4spk-v2.nemo` |

   如果想改用 YOLO-World 通用模型，需要自行下载 `yolov8m-worldv2.pt` 到 `models/`、CLIP 的 `ViT-B-32.pt` 到 `models/clip/`，并把 `vision.classes` 填上要识别的类名。

5. 启动 GPT-SoVITS。

6. 启动 VRChat。

7. 启动雪儿：

   ```powershell
   .\run.bat
   ```

   第一次启动会自动把 `config.example.yml` 复制成 `config.yml`。

8. 打开管理面板 `http://127.0.0.1:8790`，填入大模型的 API key，按 `Ctrl+C` 停止后重新运行 `run.bat`。

让雪儿的声音进入游戏：在 VRChat 里把麦克风设备设为 CABLE Output；再把配置里的 `tts.output_device` 设为 `CABLE Input (VB-Audio Virtual Cable)`。输出设备名可以用下面的命令查看。

## 常用命令

在项目根目录运行：

| 命令 | 作用 |
|---|---|
| `.\run.bat` | 正式运行，`Ctrl+C` 停止 |
| `.venv\Scripts\python.exe snow.py --dry-run` | 检查配置和各项依赖，不运行 |
| `.venv\Scripts\python.exe snow.py --list-devices` | 列出声音输出设备 |
| `.venv\Scripts\python.exe snow.py --test-llm` | 测试大模型连接 |
| `.venv\Scripts\python.exe snow.py --test-tts 你好` | 测试语音合成 |
| `.venv\Scripts\python.exe snow.py --test-asr 文件.wav` | 测试语音识别 |
| `.venv\Scripts\python.exe snow.py --test-move` | 测试游戏里的移动 |
| `.venv\Scripts\python.exe snow.py --catalog` | 已停用，见“表情和动作”一节 |
| `.venv\Scripts\python.exe -m pytest tests -q` | 运行单元测试 |

## 表情和动作（暂不可用）

让雪儿做角色自带的表情和舞蹈，相关实现代码已经有了，但目前停用。原因是 VRChat 的 OSC 只向外部程序开放参数名（例如 `Facial Ex`、`VRCEmote`），不提供游戏里按 R 键看到的表情、舞蹈菜单和这些参数数值的对应关系。雪儿因此无法知道某个数值对应哪个表情或哪支舞蹈，也就无法让角色做出指定的表情和舞蹈。

相关代码保留在 `aisnow/app.py`、`aisnow/avatar.py` 和 `aisnow/llm.py` 中，调用处已注释并写明原因。通用动作（招手、鼓掌、指、欢呼、跳舞、后空翻）不依赖角色菜单，仍然可用。

## 配置

所有设置都在 `config.yml` 里，没写的项使用默认值。主要几块：

| 配置段 | 内容 |
|---|---|
| `llm` | 接口地址、模型名、API key |
| `persona` | 雪儿的名字、主人名字、性格设定、自我介绍 |
| `wake` | 唤醒词 |
| `memory` | 记忆存放目录、自动总结的阈值 |
| `asr` | 语音识别环境、模型位置、最多区分几个说话人 |
| `tts` | GPT-SoVITS 接口、音色、输出设备 |
| `osc` | OSC 端口、自带表情对应的参数、转向速度 |
| `modes` | 默认模式、跟随和搭讪的各项阈值 |
| `vision` | 检测模型、识别分辨率、每秒识别次数、视场角 |
| `rss` | 大模型可以调用的联网接口（时间、天气等） |
| `capture` | 游戏进程名、停顿多长算一句话说完 |
| `panel` | 管理面板的地址和端口 |

## 测试

```powershell
$env:TMP="$PWD\.tmp"; $env:TEMP=$env:TMP
.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider
```

目前有 76 个测试，不需要连接 VRChat 或网络。
