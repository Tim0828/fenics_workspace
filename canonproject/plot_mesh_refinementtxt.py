import matplotlib.pyplot as plt

folder_path = "canonproject/output/"
file_path = f"{folder_path}mesh_refinement.txt"

iters = []
cells = []
eta_max = []
eta_mean = []
eps = []

with open(file_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()
    header = None
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith('Iter'):
            header = line.split()
            continue
        if header:
            parts = line.split()
            if len(parts) == 5:
                iters.append(int(parts[0]))
                cells.append(int(parts[1]))
                eta_max.append(float(parts[2]))
                eta_mean.append(float(parts[3]))
                eps.append(float(parts[4]))

# plot 1: convergence of error indicators over AMR iterations
plt.figure(figsize=(8, 5))
plt.plot(iters, eta_max, 'o-', label='Local estimate $\\eta_{\\max}$', color='blue')
plt.plot(iters, eta_mean, 's-', label='Local estimate mean $\\eta$', color='orange')
plt.plot(iters, eps, '^-', label='Global estimate $\\varepsilon$', color='green')
plt.yscale('log')
plt.xlabel('AMR iteration')
plt.ylabel('Error indicator')
plt.title('Error Estimate over AMR Iterations')
plt.grid(True)
plt.legend()
plt.savefig(f'{folder_path}amr_convergence.png', dpi=300)

# plot 2: convergence of error indicators vs number of cells (mesh size)
plt.figure(figsize=(8, 5))
plt.loglog(cells, eta_max, 'o-', label='Local estimate $\\eta_{\\max}$', color='blue')
plt.loglog(cells, eta_mean, 's-', label='Local estimate mean $\\eta$', color='orange')
plt.loglog(cells, eps, '^-', label='Global estimate $\\varepsilon$', color='green')
plt.xlabel('Number of cells')
plt.ylabel('Error indicator')
plt.title('Error Estimate convergence with Mesh Refinement')
plt.grid(True)
plt.legend()
plt.savefig(f'{folder_path}amr_convergence_cells.png', dpi=300)