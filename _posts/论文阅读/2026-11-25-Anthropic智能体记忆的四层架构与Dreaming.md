---
categories: [机器学习]
tags: [大语言模型, 智能体, 长期记忆, 上下文工程, Dreaming, CL-Bench]
title: "Anthropic Agent Memory：写什么、何时整理、如何跨会话复用"
---

**原文** The components of agent memory  
**链接** [Anthropic Engineering 原文](https://www.anthropic.com/research/components-of-agent-memory)  
**机构** Anthropic Engineering  
**作者** Lance Martin  
**发表** 2026 年 11 月 6 日，工程博客  
**笔记时间** 2026 年 11 月 25 日

**图表** 正文保留 Anthropic 原文图 1–15 的编号，图表由 Monika Tuchowska 绘制。 [原文与致谢](https://www.anthropic.com/research/components-of-agent-memory)

> Memory can be a prediction about what the future will need.

这是原文的小节标题。Agent 写下一条事实或规则时，就在判断未来的任务是否还会用到它。因为写入时看不到未来任务，Anthropic 把记忆设计成不同层次，让 Claude 能在当下记下重要信息，也能在会话之间回看记录、修订规则和整理检索入口。 [原文对应小节](https://www.anthropic.com/research/components-of-agent-memory#memory-can-be-a-prediction-about-what-the-future-will-need)

## 1. 基础信息与核心目标

### 1.1 原文所说的 Agent Memory

Anthropic 将 Agent Memory 定义为 Claude 从交互与任务中获得、跨会话保留，并能在以后读入上下文的知识。实现载体可以是文件、笔记目录或 Wiki。模型权重更新、单会话的上下文学习，以及为了继续当前会话而压缩早期对话的 compaction，分别属于训练或会话上下文管理。 [原文定义](https://www.anthropic.com/research/components-of-agent-memory#memory-notes)

截图作者提出的“记忆应该成为模型的原生能力”可以拆成两个研究问题。一是模型能否自己判断什么值得写入、何时读取以及怎样验证，二是系统把跨会话状态保存在哪里。原文用外部可读写文件承载状态，重点观察第一个问题。 [Anthropic 原文](https://www.anthropic.com/research/components-of-agent-memory)

### 1.2 什么信息值得写入长期记忆

以原文的数据库任务为例，题目答错后可以留下三种东西：上一题的正确答案、一条对错误原因的猜测，或者一条查过数据后确认适用范围的规则。正确答案能帮助重答旧题，猜测能指导验证，规则才有机会迁移到下一道问法不同的题。能否解释规则从何而来，决定后来读到它的 Agent 能否判断当前问题仍然适用。 [Anthropic 原文，图 3](https://www.anthropic.com/research/components-of-agent-memory)

**本文解读**　保存价值取决于未来复用的可能性、重新取得信息的成本和写错后的影响。游戏里此刻的余额随时能从界面读到，且很快变化。花费多轮动作才确认的路线约束，即使短期用不上，遗忘后的代价也更高。同一个事实放在原始记录和每次启动都注入的上下文里，影响范围也不同。 [Anthropic 原文，图 4、13](https://www.anthropic.com/research/components-of-agent-memory)

## 2. 方法详解：四层记忆怎样协作

| 层 | 保存什么 | 何时读入 | 主要取舍 |
|---|---|---|---|
| 会话记录（transcripts） | 对话、动作和反馈等原始事件 | 查询细节或核查笔记时 | 证据保真度高，历史增长后定位成本更高 |
| 记忆笔记（memory notes） | Agent 写下的观察、计划和规则 | 后续任务按需读取 | 写入后即可复用，单次会话看到的证据有限 |
| 记忆表示（memory representations） | 跨记录汇总的主题页、Wiki 与链接 | 按主题查找或汇总多个来源时 | 便于定位和整合，维护需要计算与验证 |
| 预注入上下文（injected context） | 启动时就需要的少量信息或索引 | 每次会话启动时加载 | 省去发现和搜索步骤，占用固定的上下文预算 |

四层描述的是不同访问方式和抽象粒度。一条笔记可以从会话直接写入，也可以由离线流程从多次会话整理出来。整理流程可以更新 Wiki、把常用条目提升到启动层，或者把细节下移、在启动层只保留入口。 [Anthropic 原文，图 1、2、9、13](https://www.anthropic.com/research/components-of-agent-memory)

![会话记录、记忆笔记、Wiki 等记忆表示和预注入上下文构成四层记忆，Dreaming 可以在各层之间整理信息。](/static/img/anthropic-agent-memory/figure-01.png)

*图 1　跨会话记忆的四层结构及 Dreaming 的整理路径。*

```text
当前会话 → 留下原始记录，也可立即写笔记
                         ↓
会话之间 → 对照原始记录核验笔记，合并主题，修订索引
                         ↓
未来会话 → 启动时读取少量索引，按问题查笔记、Wiki 或原始记录
```

### 2.1 会话内写入与会话间整理

会话内写入保留当时的任务语境，下一轮就有机会复用，代价是写笔记会争用当前任务的时间和注意力。Dreaming 指会话间的后台整理，可以跨会话比对证据、改写旧笔记或补全链接。整理需要额外计算，产物也要等后台流程完成后才能使用。原文借用了 sleep-time compute 的思路，即在查询到来前先做一部分可复用的工作。 [Anthropic 原文](https://www.anthropic.com/research/components-of-agent-memory) · [Sleep-time Compute](https://arxiv.org/abs/2504.13171)

![箭头从当前会话直接指向记忆笔记层，表示 Claude 可以随任务进行写入重要观察。](/static/img/anthropic-agent-memory/figure-02.png)

*图 2　Claude 在会话中直接写入记忆笔记。*

### 2.2 哪些信息值得在启动时加载

启动注入适合会直接改变下一次操作的约束，或会引导 Agent 找到后续信息的索引。候选项每次都占 token，错误也会被反复带入。原文以 Claude Code 为例，自动记忆在启动时从 `MEMORY.md` 读取至多 200 行或 25 KB，以先达到的上限为准，更详细的主题笔记按需读取。这个设计让 Agent 先知道有哪些信息、到哪里找，再根据当前任务分配读取预算。 [Anthropic 原文，图 13](https://www.anthropic.com/research/components-of-agent-memory#dreaming-can-promote-notes-up-the-memory-hierarchy) · [Claude Code 自动记忆文档](https://code.claude.com/docs/en/memory)

![Dreaming 将选定内容提升到预注入上下文层，下一会话启动时加载这一层，其他层按需读取。](/static/img/anthropic-agent-memory/figure-13.png)

*图 13　将少量记忆提升到下一会话的启动上下文。*

## 3. 实验分析：在线记忆的写入与验证

### 3.1 CL-Bench 1.0 数据库任务

Anthropic 用 Claude Managed Agents 运行数据库问答，每题开启一个新会话。Agent 作答后收到正确解答，可以写下笔记供后续题目读取。无状态对照不保留跨题状态，记忆组则有一个持久文件目录，初始提示只告知目录可用。图 3 对比该任务上 30 道题的平均奖励。 [Anthropic 原文，图 3](https://www.anthropic.com/research/components-of-agent-memory#memory-can-be-a-prediction-about-what-the-future-will-need) · [提示设置](https://www.anthropic.com/research/components-of-agent-memory#steering-claude-to-write-memory)

按任务文档，Agent 要用 SQL 探索陌生的 SQLite 数据库。不同商品组可能用美元或美分存价格，也可能用秒级或毫秒级时间戳。同一知识可以帮助后续多道题少查几次表。答错、超时或超预算得 0 分，答对时根据探索查询数占预算的比例扣分，因此平均奖励同时反映答案和查询效率。 [Database Exploration 任务说明](https://github.com/pgasawa/continual-learning-bench/blob/main/src/tasks/database_exploration/README.md#metrics)

| 模型 | 无状态 | 有记忆目录 | 平均奖励差值 |
|---|---:|---:|---:|
| Claude Opus 5.5 | 0.655 | 0.838 | +0.183 |
| Claude Sonnet 5.5 | 0.644 | 0.833 | +0.189 |
| Claude Opus 5 | 0.564 | 0.828 | +0.264 |
| Claude Opus 4.7 | 0.383 | 0.700 | +0.317 |
| Claude Sonnet 5 | 0.306 | 0.610 | +0.304 |
| Claude Sonnet 4.6 | 0.330 | 0.364 | +0.034 |

![左侧柱状图比较六个 Claude 模型在无状态与有记忆目录条件下的平均奖励，右侧折线图展示 30 道题的累计平均奖励。](/static/img/anthropic-agent-memory/figure-03.png)

*图 3　CL-Bench 数据库任务的模型对照与答题过程。*

笔记内容揭示了这组分数的差异。Sonnet 4.6 留下分散且未经验证的猜测。Opus 4.7 把笔记合到一个参考文档并区分已验证与待确认的事实。Sonnet 5 根据评分反馈标记答案或记下更正。到 Opus 5，笔记通常包含可复用的规则、验证依据和已发现的陷阱，Opus 5.5 和 Sonnet 5.5 也能形成这个闭环。模型较强时，无状态基线也会提高，因此应同时观察**使用记忆后的分数**和**相对自身基线的增量**。 [Anthropic 原文，图 3](https://www.anthropic.com/research/components-of-agent-memory)

### 3.2 提示词干预把记忆使用拆开

给 Sonnet 4.6 加上“作答前查看记忆，再主动验证猜测”的提示后，平均奖励从 0.364 升至 0.641。两项指令同时变化，分数无法单独归因给读取或验证。原文另观察到，无需这类提示时，Sonnet 5 约九成情况会先读记忆，Sonnet 4.6 则不到一半。另一组实验要求仅记录失败，Opus 5 和 Opus 4.7 从记忆获得的增益分别少了 0.234 和 0.150。**本文解读**　失败能提示哪里有问题，成功案例和验证结果也能帮助界定一条规则何时成立。 [Anthropic 原文，图 5](https://www.anthropic.com/research/components-of-agent-memory#steering-claude-to-write-memory)

![左图显示读取和验证提示把 Sonnet 4.6 的平均奖励推到 0.641，右图显示只记录失败会降低三款模型从记忆获得的增益。](/static/img/anthropic-agent-memory/figure-05.png)

*图 5　读取与验证提示的效果，以及“只记录失败”对记忆增量的影响。*

### 3.3 宝可梦案例：记录量与任务进展的关系

Anthropic 从两个模型玩《Pokémon Red》的过程中各取一次运行，比较约一万步的记忆目录。文中报告 Sonnet 3.7 留下 413 个文件，取得 1 枚徽章。Fable 5 共留 10 个文件，取得 4 枚徽章。Sonnet 3.7 保存了大量战斗、道具和角色遭遇，旧记录随游戏状态变化逐渐失效。Fable 5 把当前目标放在 `global.md`，将路线计划和通过实践检验的策略放在主题目录。Sonnet 3.7 曾连续 17 步只整理文件，没有执行游戏动作。案例展示了记忆维护怎样占用任务预算。模型和写入策略同时变化，单次对照无法分离两者的贡献。 [Anthropic 原文，图 4](https://www.anthropic.com/research/components-of-agent-memory#claude-has-learned-to-judge-salience)

![同尺度的矩形树图按字符数表示记忆目录大小。Sonnet 3.7 有 413 个文件，Fable 5 有 10 个。](/static/img/anthropic-agent-memory/figure-04.png)

*图 4　两款模型玩宝可梦时形成的记忆目录。*

## 4. 实验分析：Dreaming 的纠错与组织

### 4.1 基于原始记录修正错误记忆

Claude 把月见山入口附近的宝可梦中心错记在山的东侧，随后把错误位置当成任务已完成的依据。它因此继续往前走，落下单向台阶又回到来路。Anthropic 让 Claude 用原会话记录复核笔记并修正方位。图 8 展示的三条运行轨迹中，纠错组在第 1,935 次动作抵达华蓝市，原始笔记组和无记忆组都未在所示运行中抵达。 [Anthropic 原文，图 6–8](https://www.anthropic.com/research/components-of-agent-memory#dreaming-can-correct-memory)

![Dreaming 从会话记录读取原始证据，沿高亮路径回到记忆笔记层并修正条目。](/static/img/anthropic-agent-memory/figure-06.png)

*图 6　根据原会话记录复核并修正记忆。*

![月见山地图对比。原始笔记让 Claude 朝下一座城市前进并掉下台阶，纠错后的笔记引导它返回洞穴入口。](/static/img/anthropic-agent-memory/figure-07.png)

*图 7　采用原始笔记与修正后笔记时，Claude 在月见山选择的路线。*

![折线图比较无记忆、原始笔记和记忆加 Dreaming 三条轨迹，只有纠错后的一次运行抵达华蓝市。](/static/img/anthropic-agent-memory/figure-08.png)

*图 8　三种记忆条件下，Claude 前往华蓝市的进度。*

**本文解读**　这里的有效操作是回到有证据的观察，重判过去的结论。如果日志只保存模型自己的猜测，后台重复阅读也缺少校验依据。系统可以给笔记保留对应的记录位置，把“当时观察到什么”和“根据观察推断什么”写成两项，以便将来修订。 [Anthropic 原文，图 7、8](https://www.anthropic.com/research/components-of-agent-memory)

### 4.2 Wiki 为搜索提供跨文档结构

![Dreaming 从会话记录和记忆笔记提炼内容，写入 Wiki 等结构化记忆表示。](/static/img/anthropic-agent-memory/figure-09.png)

*图 9　从原始记录和笔记构建带链接的记忆表示。*

Anthropic 用 Stainless 约 35 万份内部文件、约 4.2 亿 token 的语料设计了 25 个问题。Opus 5 在最多 128 个会话中逐步搜索资料、合并重复条目并核查来源，使用一份共享日志接续前面会话的进度。图 10 的百分比按满足的**评分项**计算。 [Anthropic 原文，图 10](https://www.anthropic.com/research/components-of-agent-memory#dreaming-can-build-new-memory-representations)

| 答题时可用资源 | 2 个整理会话 | 128 个整理会话 |
|---|---:|---:|
| 只搜索原文 | 53%（对照） | 53%（对照） |
| 只读 Wiki | 13% | 48% |
| 搜索原文并读 Wiki | 54% | 61% |

![中间的折线图显示 Wiki 构建投入与答题得分。两侧的网络图对比整理 2 次和 128 次后的 Wiki 页面及链接。](/static/img/anthropic-agent-memory/figure-10.png)

*图 10　Wiki 增长过程中，三种取证方式的评分项覆盖率及页面链接结构。*

原文同时报告搜索加 Wiki 的答题阶段约省 2 万 token/题。构建和维护 Wiki 另有计算成本，判断总成本还需要实际复用次数。只读 Wiki 的 48% 低于只搜索的 53%，而两者结合达到 61%。**本文解读**　Wiki 先提供概念和文档之间的线索，原始搜索负责确认细节和补回未进 Wiki 的证据。这两条取证路径在该语料上有互补性。 [Anthropic 原文，图 10](https://www.anthropic.com/research/components-of-agent-memory)

### 4.3 原始材料的结构决定 Wiki 的收益

并购问答测试包含 24 个问题，多数需要结合多份材料。图 11 左侧标红、标橙的项目中，查阅 Wiki 得 87%，仅搜索得 73%。在 Harvey LAB 的另一项任务中，大多数证据集中于一份交易概览，Wiki 收益不明显。还有一次，115 KB 的原始文件扩成 203 KB 的 Wiki，部分页面缺少链接。三组案例表明，Wiki 的价值取决于是否提前完成了有复用价值的归纳、索引或证据关联。 [Anthropic 原文，图 11、12](https://www.anthropic.com/research/components-of-agent-memory#dreaming-can-build-new-memory-representations) · [Harvey Legal Agent Benchmark](https://github.com/harveyai/harvey-labs)

![两组连线图将评分项映射到所需文档。左图多项依赖多个来源，右图多数集中在交易概览。](/static/img/anthropic-agent-memory/figure-11.png)

*图 11　两个法律任务的证据分布。左侧多为跨文档问题，右侧多可在单份文档里找到。*

![115 KB 的十份源文件经整理变成 203 KB 的 Wiki，共有 68 页和 255 条链接。](/static/img/anthropic-agent-memory/figure-12.png)

*图 12　过度展开的 Wiki 达到源文件大小的约 1.77 倍。*

### 4.4 任务目标影响笔记粒度和并发写入方式

另一项合同简报任务起初让多个 Agent 同时写共享表，摘要丢掉部分条款细节，并发保存也覆盖了已写内容，最终命中 41/57 个评分项。修改后按合同分配页面，每页由单个 Agent 写入并保留条款原文，命中 57/57 个评分项。两个干预同时发生，这个结果支持整套新写法在该任务上的效果。 [Anthropic 原文，图 14](https://www.anthropic.com/research/components-of-agent-memory#dreaming-can-focus-memory-on-a-specific-goal)

![多个 Agent 写同一个共享页会互相覆盖，保留 41 项合同事实。按合同各写一页并保留条款原文后，57 项全部保留。](/static/img/anthropic-agent-memory/figure-14.png)

*图 14　从并发写共享表改为每份合同单独写页后的事实覆盖对比。*

原文还展示了第二轮整理如何定位指向缺页的链接：把九处引用改到同一合同的有效页面，并新建索引等三个页面。这说明后台整理也能维护页面之间的关系，即使底层事实本身没有变化。 [Anthropic 原文，图 15](https://www.anthropic.com/research/components-of-agent-memory#dreaming-can-fill-in-gaps-a-session-leaves-behind)

![Wiki 网络图显示，第二轮 Dreaming 把九条缺页链接改向有效页面，并将页面数从 38 增加到 41。](/static/img/anthropic-agent-memory/figure-15.png)

*图 15　第二轮 Dreaming 前后的 Wiki 链接网络。*

## 5. 关键结论与讨论

### 5.1 哪些结论可以从实验得到

- **写入质量可以通过未来行为检验。** 数据库实验里的反馈及时、任务之间有可迁移规律，适合观察规则是否被验证并再次使用。没有确定反馈的开放式任务中，重复出现的推测仍然可能是错的。 [Anthropic 原文，图 3、5](https://www.anthropic.com/research/components-of-agent-memory)
- **离线纠错依赖可复核材料。** 月见山案例揭示错误笔记怎样改变动作。它提供一条可追踪的机制证据，成功率仍需在更多初始状态和重复运行中估计。对于会变化的环境，还要区分旧记录当时是否正确、今天是否仍然有效。 [Anthropic 原文，图 7、8](https://www.anthropic.com/research/components-of-agent-memory)
- **Wiki 的投入取决于未来的问题分布。** 高复用的跨文档问题有机会摊薄整理成本。若常见查询用一次搜索就能找到，维护完整 Wiki 的收益更有限。原文的实验覆盖不同任务、模型与评分方式，适合按任务读差异。 [Anthropic 原文，图 10–12](https://www.anthropic.com/research/components-of-agent-memory)

原文把整理频率留作开放问题。逐条复查会增加计算开销，可以优先检查容易失效或频繁被引用的条目。**本文解读**　适合尽快写入的内容和适合优先复查的内容可以不同。刚确认的用户约束适合即时写入，依赖外部状态且经常被用来作决定的规则则更需要定期回到来源核验。 [原文讨论](https://www.anthropic.com/research/components-of-agent-memory#thinking-backward-looking-forward)

### 5.2 与 LongMemEval 放在一起看

LongMemEval 把聊天助手的记忆拆成索引、检索和阅读，用已标注的历史证据分别检查能否找回信息、能否按时间或更新关系使用证据。Anthropic 补充了主动写入和维护的过程，讨论 Agent 从任务反馈里提炼什么、什么时候重新检查，以及哪些内容值得提前放进以后会话。结合两篇，可以定位一次记忆失败发生在哪里：**证据没有保存、证据已存但没被找到、笔记整理错了，或 Agent 在作答时误用了正确证据。** [LongMemEval 论文](https://arxiv.org/abs/2410.10813) · [本站 LongMemEval 阅读笔记]({% post_url 论文阅读/2026-10-16-LongMemEval聊天助手长期交互记忆评测详解 %}) · [Anthropic 原文](https://www.anthropic.com/research/components-of-agent-memory)

### 5.3 一个可检验的扩展实验

**本文延伸**　固定模型、任务顺序、反馈和总 token 预算，比较三组：只检索原始记录，原始记录加在线笔记，再加可追溯来源的后台修订。用后半段任务检验规则迁移，并在部分题目中途改变约束，记录错误规则的沿用次数、从更正到生效的间隔、正答率，以及每道题摊销后的整理与答题 token。这样既能度量记忆带来的复用收益，也能看出修订滞后何时抵消了收益。该设计延伸自原文的数据库闭环和离线纠错案例。 [Anthropic 原文，图 3、8、10](https://www.anthropic.com/research/components-of-agent-memory)

## 6. 原文与相关资料

- Lance Martin，Anthropic Engineering，2026 年 11 月 6 日。 [The components of agent memory](https://www.anthropic.com/research/components-of-agent-memory)
- Continual Learning Bench 团队发布说明。 [Continual Learning Bench 1.0](https://continual-learning-bench.com/news/cl-bench-1-0/)
- Lin 等，关于如何把一部分计算放到查询之前。 [Sleep-time Compute: Beyond Inference Scaling at Test-time](https://arxiv.org/abs/2504.13171)
- Wu 等，关于交互式助手长期记忆的评测与诊断。 [LongMemEval](https://arxiv.org/abs/2410.10813)
- Anthropic 的后台整理示例和启动记忆文档。 [Dreaming with a dynamic workflow](https://platform.claude.com/cookbook/managed-agents-cma-dreaming-with-a-dynamic-workflow) · [Claude Code 自动记忆](https://code.claude.com/docs/en/memory)
