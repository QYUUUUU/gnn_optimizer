import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# ==========================================
# 1. THE LANDSCAPES (Multilevel Setup)
# ==========================================
def landscape_macro(x, y):
    # A large, gentle bowl pointing towards [2.0, 2.0]
    return 0.5 * ((x - 2.0)**2 + (y - 2.0)**2)

def landscape_micro(x, y):
    # The raw, noisy map with trigonometric craters
    bowl = landscape_macro(x, y)
    noise = 0.4 * torch.sin(5 * np.pi * x) * torch.cos(5 * np.pi * y)
    return bowl + noise

# ==========================================
# 2. THE OPTIMIZER (OFFO + Bound Constraints)
# ==========================================
class OFFO_Bound_AdaGrad(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-2, lower_bound_x=None, upper_bound_x=None, lower_bound_y=None, upper_bound_y=None):
        defaults = dict(lr=lr, 
                        lb_x=lower_bound_x, ub_x=upper_bound_x,
                        lb_y=lower_bound_y, ub_y=upper_bound_y)
        super().__init__(params, defaults)

    @torch.no_grad() 
    def step(self, closure=None):
        loss = None
        if closure is not None: loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None: continue
                
                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state['step'] = 0
                    state['sum_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)

                state['step'] += 1
                
                # 2023: Objective-Function-Free AdaGrad update
                state['sum_sq'].addcmul_(grad, grad)
                std = state['sum_sq'].sqrt().add_(1e-10)
                p.addcdiv_(grad, std, value=-group['lr'])

                # 2025: Domain Decomposition Bound Constraints
                if group['lb_x'] is not None and group['ub_x'] is not None:
                    p[0].clamp_(min=group['lb_x'], max=group['ub_x'])
                if group['lb_y'] is not None and group['ub_y'] is not None:
                    p[1].clamp_(min=group['lb_y'], max=group['ub_y'])

        return loss

# ==========================================
# 3. DOMAIN DECOMPOSITION (Dynamic Parallel Setup)
# ==========================================
# --- DYNAMIC GRID CONFIGURATION ---
grid_size = 3  # Change this! e.g., 2 makes a 2x2 grid (4 domains), 3 makes 3x3 (9 domains).
map_size = 4.0
domain_size = map_size / grid_size

domains = []
# Automatically generate the geographic slices
for i in range(grid_size):
    for j in range(grid_size):
        lb_x = i * domain_size
        ub_x = (i + 1) * domain_size
        lb_y = j * domain_size
        ub_y = (j + 1) * domain_size
        
        # Drop the hiker right in the middle of their assigned domain
        start_x = lb_x + (domain_size / 2.0)
        start_y = lb_y + (domain_size / 2.0)
        
        domains.append({
            "name": f"Domain {i},{j}",
            "start": [start_x, start_y],
            "bounds": (lb_x, ub_x, lb_y, ub_y)
        })

swarm_params = []
swarm_opts = []
swarm_paths = []

for d in domains:
    p = torch.tensor(d["start"], requires_grad=True)
    lb_x, ub_x, lb_y, ub_y = d["bounds"]
    # Initialize the custom optimizer with strict geographic fences
    opt = OFFO_Bound_AdaGrad([p], lr=0.15, 
                             lower_bound_x=lb_x, upper_bound_x=ub_x, 
                             lower_bound_y=lb_y, upper_bound_y=ub_y)
    swarm_params.append(p)
    swarm_opts.append(opt)
    swarm_paths.append([])

# ==========================================
# 4. THE MULTILEVEL TRAINING LOOP
# ==========================================
epochs_macro = 150 # Phase 1: Smoothed Map
epochs_micro = 150 # Phase 2: Noisy Map

print(f"Deploying {len(domains)} parallel optimizers on a {grid_size}x{grid_size} grid...")

for _ in range(epochs_macro):
    for i in range(len(domains)):
        swarm_paths[i].append(swarm_params[i].clone().detach().numpy())
        swarm_opts[i].zero_grad()
        loss = landscape_macro(swarm_params[i][0], swarm_params[i][1])
        loss.backward()
        swarm_opts[i].step()

for _ in range(epochs_micro):
    for i in range(len(domains)):
        swarm_paths[i].append(swarm_params[i].clone().detach().numpy())
        swarm_opts[i].zero_grad()
        loss = landscape_micro(swarm_params[i][0], swarm_params[i][1])
        loss.backward()
        swarm_opts[i].step()

swarm_paths = [np.array(path) for path in swarm_paths]

final_elevations = [landscape_micro(p[0], p[1]).item() for p in swarm_params]
winner_idx = np.argmin(final_elevations)

# ==========================================
# 5. VISUALIZATION
# ==========================================
x_grid = np.linspace(0.0, map_size, 200)
y_grid = np.linspace(0.0, map_size, 200)
X, Y = np.meshgrid(x_grid, y_grid)
Z = landscape_micro(torch.tensor(X), torch.tensor(Y)).numpy()

plt.figure(figsize=(12, 10))
plt.contourf(X, Y, Z, levels=60, cmap='terrain', alpha=0.8)

# Dynamically draw the Domain Decomposition grid (Electric Fences)
for i in range(1, grid_size):
    boundary_pos = i * domain_size
    plt.axvline(boundary_pos, color='red', linestyle='--', linewidth=1.5)
    plt.axhline(boundary_pos, color='red', linestyle='--', linewidth=1.5)

# Generate distinct colors for however many domains we have
color_map = cm.get_cmap('hsv', len(domains) + 1)

for i in range(len(domains)):
    label = f'{domains[i]["name"]} {"(WINNER)" if i == winner_idx else ""}'
    lw = 4 if i == winner_idx else 1.5
    c = 'white' if i == winner_idx else color_map(i)
    
    # Plot the path
    plt.plot(swarm_paths[i][:, 0], swarm_paths[i][:, 1], color=c, marker='.', 
             linestyle='-', label=label, linewidth=lw, markersize=2)
    
    # Mark starting point
    plt.plot(domains[i]["start"][0], domains[i]["start"][1], color=c, marker='o', markersize=6, markeredgecolor='black')

# Mark the Global Minimum [2.0, 2.0]
plt.plot(2.0, 2.0, 'y*', markersize=25, markeredgecolor='black', label='Global Minimum')

plt.xlim(0.0, map_size)
plt.ylim(0.0, map_size)
plt.title(f'Multilevel OFFO + Bound-Constraints ({grid_size}x{grid_size} Dynamic Grid)')
plt.xlabel('Parameter X')
plt.ylabel('Parameter Y')

# Only show legend if the grid isn't too massive (otherwise it covers the plot)
if len(domains) <= 16:
    plt.legend(loc='lower left', fontsize='small')

plt.grid(True, alpha=0.2)
plt.show()

print(f"\nSimulation Complete. The hiker in {domains[winner_idx]['name']} found the lowest valley!")