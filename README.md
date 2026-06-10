# 扫雷 AI - CPU 版本

这是一个使用约束传播推理的扫雷 AI 实现，与 CUDA GPU 版本完全兼容。

## 核心组件

- `philox_python.py` - Philox-4x32 PRNG 的 Python 实现
- `philox_saolei.py` - 使用 Philox RNG 的扫雷环境及 AI 引擎

## Philox RNG

Philox 是一个计数器-based 的伪随机数生成器，与 CUDA 版本的实现完全兼容：

```python
from philox_python import PhiloxRNG

rng = PhiloxRNG(seed=12345, counter=0)
print(rng.rand(100))      # [0, 100) 范围内的随机整数
rng.shuffle([1, 2, 3, 4])  # Fisher-Yates 洗牌
```

## 扫雷 AI

`PhiloxMinesweeperEnv` 类提供与 CUDA 版本相同的地雷生成逻辑。`PhiloxHeuristicEngine` 实现迭代约束传播推理：

```python
from philox_saolei import PhiloxMinesweeperEnv, PhiloxHeuristicEngine

env = PhiloxMinesweeperEnv(rows=8, cols=8, mines=10, seed=2026)
engine = PhiloxHeuristicEngine(env)

while not env.done:
    action, cell, reason = engine.choose()
    if action == "flag":
        env.toggle_flag(cell[0], cell[1])
    else:
        env.reveal(cell[0], cell[1])
```

## AI 算法

1. **迭代推理**: 反复扫描已揭示格子，如果周围地雷数已满足或等于隐藏格数，则确定安全格或地雷
2. **概率估计**: 当推理无法继续时，计算每个候选格子的地雷概率并选择最低的

## 测试

```bash
python philox_saolei.py
```

## 与 GPU 版本的关系

此版本与 [cuda-minesweeper](https://github.com/yourusername/cuda-minesweeper) 共享相同的 RNG 和 AI 逻辑，确保结果一致性。
