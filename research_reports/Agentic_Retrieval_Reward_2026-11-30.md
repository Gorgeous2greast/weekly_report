#  Agentic RL 动态检索奖励优化专项调研 - 2026-11-30

## 🧠 核心研究范式 (Core Paradigms)

### 证据链驱动的深搜子轨迹奖励与信用分配
面向多步深搜任务，将检索、查询重写、证据验证组织为长轨迹，并用可验证问题合成与证据链确保答案唯一。奖励优化从整条轨迹转向执行子轨迹，结合二元反馈、长度归一化似然比和子轨迹优势重加权来缓解长轨迹信用分配问题。

#### 📄 [Bathys: Advancing Deep Search Agents](https://huggingface.co/papers/2611.32660)
- **奖励设计**: 摘要中，KTO使用轨迹上的二元反馈改进基于证据的答案选择；CM-GSPO用记录rollout上下文上的长度归一化似然比优化执行子轨迹，并重加权子轨迹优势，以校正独立平均子轨迹损失带来的额外加权；训练框架包含可验证问题合成、SFT、KTO、CM-GSPO及上下文压缩。
- **💡 启发**: 可把每次检索或查询重写视为子轨迹，以证据链和唯一答案可验证性做轨迹级二元反馈，再用长度归一化与优势重加权缓解长检索轨迹的信用分配问题。

---

### 特权教师监督下的RAG奖励可靠性诊断
On-policy distillation用教师评分学生自己生成的响应；特权OPD额外给教师金答案或支持证据。该范式揭示更多信息不一定带来更好监督，并强调奖励信号与学生实际采样答案序列之间的兼容性、答案空间投影和只在active bottleneck处干预。

#### 📄 [More Informed Teachers, Less Reliable Supervision: An Empirical Analysis of Privileged On-Policy Distillation for Retrieval-Augmented Generation](https://huggingface.co/papers/2611.36826)
- **奖励设计**: OPD训练学生时由教师对学生自己生成的响应打分；特权OPD额外给教师金答案或支持证据。摘要还分析了reward rescaling、answer-space projection、answer-aware selection，以及匹配OPD与SFT所评分答案序列对梯度一致性的影响，并指出reward rescaling alone is insufficient。
- **💡 启发**: 对动态检索奖励，不要默认加入更多特权证据就更好；应让学生采样到的检索或答案token获得兼容信用，并只在active bottleneck处做答案空间投影或answer-aware选择。

---

### 单反馈部署经验中的自奖励探索
部署时任务顺序到达且用户不会重复评价同一任务多次，单rollout强化学习存在探索瓶颈。该范式从孤立任务快照扩展额外轨迹，并用live feedback作为锚分配自奖励，同时分析扩展收益何时能超过自奖励误差。

#### 📄 [Agent Learning from Single-Feedback Deployment Experience](https://huggingface.co/papers/2611.35765)
- **奖励设计**: 单rollout RL受探索瓶颈限制；SRE从isolated task snapshots扩展额外轨迹，并使用live feedback作为anchor分配self-rewards；论文给出rollout expansion收益何时能超过self-reward errors的理论分析。
- **💡 启发**: 在动态检索中若只有一次用户或环境反馈，可从任务快照分叉多条检索轨迹，用该反馈锚定自奖励，扩大检索策略探索并控制自奖励误差。

---

## ⚠️ 现有研究的局限与空白 (Gaps & Contradictions)

当前研究在奖励粒度与信用分配上存在明显矛盾：Bathys用轨迹级二元反馈和子轨迹优势重加权来优化深搜，但仍主要依赖证据链与可验证答案作为间接信号；Paper2则表明更-informed教师可能给出不兼容信用，且单纯reward rescaling不足。Paper4进一步指出单rollout反馈会带来探索瓶颈，需要自奖励扩展，但又引入self-reward误差。总体空白是：缺少直接针对“何时检索、检索多少文档、如何重写查询”等细粒度检索动作的奖励定义，现有信号多为轨迹级或子轨迹代理，且上下文压缩、长度归一化与特权证据可能混淆信用分配。

## 🚀 Top 3 可立即尝试的行动思路 (Actionable Ideas)

1. **证据锚定加子轨迹信用分配：把每次检索或查询重写作为子轨迹，以证据链是否能共同确定唯一答案做二元反馈，并对子轨迹使用长度归一化似然比与优势重加权，避免整条长轨迹平均。**

2. **单反馈自奖励探索：在只有一次环境或用户反馈时，从任务快照分叉多条检索轨迹，把live feedback当anchor分配self-reward，并监控rollout expansion收益与self-reward误差的平衡。**

3. **特权信息审慎注入：RAG奖励或教师不要盲目增加金证据；匹配学生实际采样答案序列，使用answer-aware selection或answer-space projection，且只在active bottleneck上施加，以防不兼容信用导致监督变差。**

