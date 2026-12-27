# 评测提示词表（设计稿，待确认后写入 configs）

目标：固定 seed 与采样参数，对比无 LoRA 基线、不同 epoch、不同 LoRA 权重（0.2–1.2）时的画风保真、提示词遵循度与过拟合/过载。

## 统一参数与规则

- 所有正向提示词以触发词 `tsukiyo_style` 开头；一条 prompt 固定一个 seed，权重/epoch 之间不改 prompt、seed、分辨率、步数。
- 默认分辨率 832×1216（竖图），仅 P7 纯风景用 1216×832 横图。
- 固定采样参数：`--s 30 --g 4.5 --fs 5.0`；负向提示词沿用脚本里的 `lowres, bad anatomy, bad hands, text, watermark, signature`。
- 权重扫描表（`configs/eval_weight_prompts.txt`）：P1–P6，共 6 个 prompt × 1 seed = 每权重 6 张。
- 全量评测表（`configs/eval_prompts.txt`）：P1–P8，共 8 个 prompt × 1 seed = 每 epoch 权重 1.0 时 8 张；同时作为 epoch 00 基线。
- 默认 5 epoch、6 个权重（0.2/0.4/0.6/0.8/1.0/1.2）时总样本：基线 8 + 5 × (6×6 + 8) = 228 张。
- 拼图：权重图 6 列（seed 1101–1601）× 7 行（base + 6 个权重）；epoch 对比图 8 列（P1–P8）。

## 提示词表

| 编号 | 类别/测试点 | Prompt | 尺寸 | seed | 权重扫描 | 全量 w=1.0 | 观察点 |
|---|---|---|---|---|---|---|---|
| P1 | 脸部近景 | `tsukiyo_style, 1girl, solo, close-up portrait, long pink hair, blue eyes, gentle smile, soft blush, white dress, cherry blossoms, soft pastel colors, clean lineart, detailed eyes, shallow depth of field` | 832×1216 | 1101 | ✅ | ✅ | 眼睛/线稿/粉彩/脸部是否随权重变强或崩坏 |
| P2 | 教室场景 | `tsukiyo_style, 1girl, solo, school uniform, sitting by classroom window, afternoon sunlight, gentle smile, wooden desk, curtains, detailed background, depth of field` | 832×1216 | 1201 | ✅ | ✅ | 场景、窗光、背景细节与人物融合 |
| P3 | 咖啡店/手与道具 | `tsukiyo_style, 1girl, solo, cat ears, holding a cup, cozy cafe, warm lighting, soft colors, wooden table, pastries, detailed background` | 832×1216 | 1301 | ✅ | ✅ | 手部、杯子、猫耳、暖光 | 
| P4 | 全身站姿 | `tsukiyo_style, 1girl, solo, full body, standing, white summer dress, straw hat, red ribbon, wind, flower field, blue sky, soft pastel colors, detailed background` | 832×1216 | 1401 | ✅ | ✅ | 全身比例、手脚、服装褶皱 |
| P5 | 夏日祭夜景 | `tsukiyo_style, 1girl, solo, summer festival, yukata, night sky, fireworks, paper lanterns, soft pastel colors, detailed background` | 832×1216 | 1501 | ✅ | ✅ | 复杂背景、夜色对比、和服细节 |
| P6 | 暗光蓝调 | `tsukiyo_style, 1girl, solo, close-up, silver hair, red eyes, rainy window, blue hour, dark room, moody lighting, controlled contrast, soft shading, detailed background` | 832×1216 | 1601 | ✅ | ✅ | 暗色调/低对比适应，是否只会粉彩 |
| P7 | 纯风景无人物 | `tsukiyo_style, no humans, landscape, scenery, quiet Japanese street, cherry blossoms, sunset, small shrine, soft pastel colors, clean lineart, detailed background` | 1216×832 | 1701 | — | ✅ | 无人物时风格是否外溢到背景/是否硬塞人物 |
| P8 | 上半身/亮色换装 | `tsukiyo_style, 1girl, solo, upper body, blonde twintails, green eyes, sailor dress, blue ribbon, seaside, bright daylight, soft colors, clean lineart, detailed background` | 832×1216 | 1801 | — | ✅ | 亮色、金发/绿眼、水手服与海边光 |
| O1 | R18 补充（手动） | `tsukiyo_style, 1girl, solo, adult, lying on bed, white lingerie, bedroom, soft morning light, blush, soft shading, detailed background` | 832×1216 | 1901 | — | — | 选完权重后单独验证成熟人体/亲密场景，不进默认拼图 |

## 备注

- P1–P6 进权重扫描，覆盖脸部、场景、手/道具、全身、夜景、暗光六类；P7、P8 只在每次权重 1.0 的全量参考里跑，用来控制耗时同时补充风景和亮色样本。
- 如果后续想省时间，可把 P6 从权重扫描移除：总样本会从 228 降到 198 张。