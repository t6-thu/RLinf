# 两机部署：server 上 OpenPI pi0.5 + edge 上 Yam 真机（Ray + RLinf）

## 你的固定地址（按你当前环境）

| 变量 | 示例值 |
|------|--------|
| `SERVER_IP` | `128.32.247.209`（hybridrobs2） |
| `EDGE_IP` | `10.44.59.128`（yshao-ROG，换 Wi‑Fi 可能变） |
| 独立集群端口 `RAY_PORT_PRIVATE` | 例：`6381`（**先**在 server 上 `ss -tlnp \| grep 6381` 确认未被占用） |

---

## A. 单独起一套 Ray（与实验室 `6306` 等共用 head 隔离）

目标：**不** `ray stop` 别人正在用的集群；你自己另起一个 **head + 独立 session 目录 + 独立端口**，只有你和 edge 连这套。

### A1) 在 **server** 上：选端口 + session 目录

```bash
# 任选一个未被占用的端口（示例 6381）
ss -tlnp | grep 6381 || echo "6381 looks free"

# 独立 session，避免 ray stop 误伤其它 Ray
export RAY_TMPDIR=/tmp/ray_rlinf_private_${USER}
export RLINF_NODE_RANK=0

ray start --head \
  --port=6381 \
  --node-ip-address=128.32.247.209 \
  --dashboard-host=0.0.0.0 \
  --dashboard-port=8270
```

若 `8270` 已被占用，换一个空闲端口。

**检查（应只有「你的」这套里的 node，至少含 server 本机）：**

```bash
export RAY_ADDRESS=128.32.247.209:6381
ray status
```

### A2) 在 **edge** 上：先退出旧集群，再只连你的 head

```bash
ray stop

export RLINF_NODE_RANK=1

# Python / Ray 版本须与 server head 一致（例：Python 3.11 + Ray 2.54.1）
ray start --address=128.32.247.209:6381
```

**检查：**

```bash
export RAY_ADDRESS=128.32.247.209:6381
ray status
```

应看到 **2 个 Active node**（server + edge）。若仍是 1 个，查防火墙 / `RLINF_NODE_RANK` / Ray 版本。

### A3) 停「只属于你」的这套集群（跑完后）

**edge：**

```bash
ray stop
```

**server（只停你用 `RAY_TMPDIR` 起的那套）：**

```bash
export RAY_TMPDIR=/tmp/ray_rlinf_private_${USER}
ray stop
```

**不要**在不知道 `RAY_TMPDIR` 的情况下在 server 上乱 `ray stop`，以免误停公共集群。

---

## B. 代码、权重与 YAML

1. **两台** 同一分支：`git pull` 对齐。
2. **server** 上放置 OpenPI 权重目录 `$CKPT`（**edge 不必拷大模型**）。
3. 编辑 `examples/embodiment/config/yam_openpi_pi05_eval_server_edge.yaml`：
   - `actor.model.model_path`、`rollout.model.model_path` → `$CKPT`
   - `camera_serials`、Yam 与 **edge 真机**一致。

---

## C. 部署运行（评测 / pi0.5 → 真机）

**仅在 server（连到你这套 Ray 的那台机器）上执行：**

```bash
cd /home/niu/RLinf
export EMBODIED_PATH=/home/niu/RLinf/examples/embodiment
export PYTHONPATH=/home/niu/RLinf:${PYTHONPATH:-}

# 必须指向「你的」这套 Ray
export RAY_ADDRESS=128.32.247.209:6381

python examples/embodiment/eval_embodied_agent.py \
  --config-path "${EMBODIED_PATH}/config" \
  --config-name yam_openpi_pi05_eval_server_edge
```

需要时覆盖权重或语言指令：

```bash
  actor.model.model_path=/path/to/openpi_checkpoint \
  rollout.model.model_path=/path/to/openpi_checkpoint \
  env.train.override_cfg.task_name='your instruction' \
  env.eval.override_cfg.task_name='your instruction'
```

含义：**rollout** 在 **server GPU** 上加载 pi0.5；**env** 在 **edge** 上通过 i2rt 控 **Yam**。

---

## D. 以后：server 训练 + edge rollout/真机

1. **Ray**：仍用 **同一套** `RAY_ADDRESS=...:6381`（或你定的端口），**edge 保持 `ray start`**。
2. **YAML**：保持 `cluster.num_nodes: 2`；`env` 永远在 **`edge_robot`**；`actor` 在 **`lab`**；`rollout` 可按显存放在 **`lab`** 或 **`edge_robot`**。
3. **入口**：在 **server** 上跑一次 `train_embodied_agent.py`（或 async 配置），**不要**在 edge 再起 driver。

---

## E. 常见问题

| 现象 | 处理 |
|------|------|
| `Version mismatch`（edge join） | edge 与 server **同 Ray 小版本 + 同 Python 主版本** |
| `ray status` 里很多 node | 共用 head 时正常；独立 head 后应只有你的节点 |
| 只想 2 台、互不干扰 | 用 **本节 A** 独立端口 + `RAY_TMPDIR` |
| OOM | 减 batch、`rollout.enable_offload`、`actor.model.openpi.use_bfloat16` 等 |
