import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import time

# ==========================================
# 1. HETEROGENEOUS DATA GENERATION (8,000 Nodes)
# ==========================================
# We simulate a "Weather Network" with dense cities and sparse rural areas
num_nodes = 10000
cluster_centers = torch.tensor([[0.5, 0.5], [3.5, 3.5], [0.5, 3.5], [3.5, 0.5], [2.0, 2.0]])
nodes_per_cluster = num_nodes // 5

features_list = []
for center in cluster_centers:
    features_list.append(center + torch.randn(nodes_per_cluster, 2) * 0.4)
features = torch.cat(features_list, dim=0)

# True labels: Predicting "Rain" based on non-linear spatial interactions
labels = (torch.sin(features[:, 0]) + torch.cos(features[:, 1]) > 0.5).float().view(-1, 1)

# Variable Edge Connectivity (Simulating irregular observation grids)
dist_sq = torch.cdist(features, features).pow(2)
adj = (dist_sq < 0.08).float() 
adj = adj / adj.sum(dim=1, keepdim=True).clamp(min=1)

# Multilevel Strategy (2023 Paper): Create "Macro" Smoothed Graph
# This averages neighbor data twice, creating a coarse global view
adj_macro = adj @ adj 

# ==========================================
# 2. GNN & CUSTOM RESEARCH OPTIMIZER
# ==========================================
class ScaleGNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.W1 = nn.Parameter(torch.randn(2, 16) * 0.1)
        self.W2 = nn.Parameter(torch.randn(16, 1) * 0.1)
    def forward(self, X, A):
        # Fully differentiable message passing
        H1 = torch.tanh(A @ X @ self.W1)
        return A @ H1 @ self.W2

class DAIMOS_Optimizer(torch.optim.Optimizer):
    """
    Implements 2023 OFFO logic (no loss evaluation) 
    and 2025 Bound Constraints (clamping).
    """
    def __init__(self, params, lr=1e-2, bounds=(-2.0, 2.0)):
        super().__init__(params, dict(lr=lr, bounds=bounds))
    @torch.no_grad()
    def step(self):
        start = time.perf_counter()
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None: continue
                state = self.state[p]
                if 'sum_sq' not in state: state['sum_sq'] = torch.zeros_like(p)
                
                # Update gradient history (AdaGrad component)
                state['sum_sq'].addcmul_(p.grad, p.grad)
                std = state['sum_sq'].sqrt().add_(1e-10)
                
                # Apply step (OFFO component - ignoring loss value)
                p.addcdiv_(p.grad, std, value=-group['lr'])
                
                # Apply Bound Constraints (2025 Paper component)
                p.clamp_(min=group['bounds'][0], max=group['bounds'][1])
        return time.perf_counter() - start

# ==========================================
# 3. THE BENCHMARKING LOOP
# ==========================================
model_adam = ScaleGNN()
model_offo = ScaleGNN()
model_offo.load_state_dict(model_adam.state_dict())

opt_adam = torch.optim.Adam(model_adam.parameters(), lr=0.01)
opt_offo = DAIMOS_Optimizer(model_offo.parameters(), lr=0.1)
criterion = nn.BCEWithLogitsLoss()

history_adam_acc, history_offo_acc = [], []
history_adam_time, history_offo_time = [], []

epochs_macro = 50  # Phase 1: Training on the blurred "Macro" map
epochs_micro = 150 # Phase 2: Fine-tuning on the raw "Micro" data

print(f"Starting High-Scale Benchmark on {num_nodes} nodes...")

for epoch in range(epochs_macro + epochs_micro):
    A = adj_macro if epoch < epochs_macro else adj
    
    # Inject Hurricane-style Sensor Noise
    noisy_X = features + torch.randn_like(features) * 0.2

    # --- Standard Adam Run ---
    opt_adam.zero_grad()
    out_a = model_adam(noisy_X, A)
    loss_a = criterion(out_a, labels)
    loss_a.backward()
    
    t0 = time.perf_counter()
    opt_adam.step()
    history_adam_time.append(time.perf_counter() - t0)
    history_adam_acc.append(((torch.sigmoid(out_a) > 0.5) == labels).float().mean().item())

    # --- Research OFFO Run ---
    opt_offo.zero_grad()
    out_o = model_offo(noisy_X, A)
    loss_o = criterion(out_o, labels)
    loss_o.backward()
    
    # Measure the computational cost of the step itself
    step_time = opt_offo.step()
    history_offo_time.append(step_time)
    history_offo_acc.append(((torch.sigmoid(out_o) > 0.5) == labels).float().mean().item())

# ==========================================
# 4. FINAL VISUALIZATION
# ==========================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12))

# --- Graph 1: Accuracy Evolution ---
ax1.plot(history_adam_acc, color='salmon', alpha=0.3)
ax1.plot(history_offo_acc, color='skyblue', alpha=0.3)
def smooth(data): return np.convolve(data, np.ones(5)/5, mode='valid')
ax1.plot(range(4, len(history_adam_acc)), smooth(history_adam_acc), color='red', label='Standard Adam', linewidth=2)
ax1.plot(range(4, len(history_offo_acc)), smooth(history_offo_acc), color='blue', label='Hybrid OFFO (2023/2025)', linewidth=2)
ax1.axvspan(0, epochs_macro, color='gray', alpha=0.1, label='Phase 1: Macro Smoothing')
ax1.set_title(f'GNN Node Classification Accuracy ({num_nodes} Nodes)')
ax1.set_ylabel('Accuracy')
ax1.legend(loc='lower right')
ax1.grid(True, linestyle='--', alpha=0.5)

# --- Graph 2: Computational Cost (Step Latency) ---
ax2.plot(np.array(history_adam_time)*1000, color='red', alpha=0.5, label='Adam Step Time (ms)')
ax2.plot(np.array(history_offo_time)*1000, color='blue', alpha=0.5, label='OFFO Step Time (ms)')
ax2.set_title('Optimization Step Latency (Computational Cost)')
ax2.set_ylabel('Time (Milliseconds)')
ax2.set_xlabel('Training Epoch')
ax2.legend()
ax2.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()

avg_reduction = (1 - np.mean(history_offo_time)/np.mean(history_adam_time)) * 100
print(f"\nAverage Latency Reduction: {avg_reduction:.2f}%")