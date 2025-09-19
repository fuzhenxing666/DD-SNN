# This code is based on the paper "Domain Decomposition Subspace Neural Network Method for Solving Linear and Nonlinear Partial Differential Equations"
# Author: Zhenxing Fu; Hongliang Liu; Zhiqiang Sheng; Baixue Xing
# Case: Numerical example with one-dimensional linear Helmholtz equation
# Link: https://arxiv.org/abs/2505.20818

import numpy as np
import torch
import time
import torch.nn as nn
from scipy.linalg import lstsq
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(device)
torch.set_default_dtype(torch.float64)

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)

set_seed(202)    

# helmholtz equation parameters
a = 0.0                 
b = 8.0                 
lamb = 10.0            

# DD-SNN parameters
learning_rate = 0.001   
N_e = 4                # number of subdomains
N_in = 200           # number of interior points per subdomain
N_b = 1                 # number of boundary points per subdomain
subspace_dim = 100     # subspace dimension
layers = [1,100,100,subspace_dim, 1]
epochs = 5000           # number of training epochs
eL = 1e-3               # termination condition for loss reduction
h = 1000                # number of evaluation points

subdomain_width = (b - a) / N_e # width of each subdomain
k = 2*(len(layers) - 2)

def exact(x):
    return torch.sin(3 * torch.pi * x + 3 * torch.pi / 20) * torch.cos(2 * torch.pi * x + torch.pi / 10) + 2

h1 = exact(torch.tensor(a))
h2 = exact(torch.tensor(b))

def ff(x):
    f = torch.sin(3 * torch.pi * x + 3 * torch.pi / 20)
    g = torch.cos(2 * torch.pi * x + torch.pi / 10)
    f_prime = 3 * torch.pi * torch.cos(3 * torch.pi * x + 3 * torch.pi / 20)
    g_prime = -2 * torch.pi * torch.sin(2 * torch.pi * x + torch.pi / 10)
    f_double_prime = -(3 * torch.pi) ** 2 * torch.sin(3 * torch.pi * x + 3 * torch.pi / 20)
    g_double_prime = -(2 * torch.pi) ** 2 * torch.cos(2 * torch.pi * x + torch.pi / 10)
    u_double_prime = f_double_prime * g + 2 * f_prime * g_prime + f * g_double_prime
    u = f * g + 2
    result = u_double_prime - lamb * u
    return result

def gen_data(subdomain_idx, num_points, data_type='uniform'):
    x_star = a + subdomain_idx * subdomain_width        
    x_end = a + (subdomain_idx + 1) * subdomain_width   
    
    if data_type == 'uniform':
        x = torch.linspace(x_star, x_end, num_points)

    elif data_type == 'gaussian':
        x = torch.tensor(np.polynomial.legendre.leggauss(num_points-2)[0])
        x = (x + 1) * (x_end - x_star) / 2 + x_star
        x = torch.cat((torch.tensor([x_star]), x, torch.tensor([x_end])))

    elif data_type == 'random':
        x = torch.rand(num_points - 2) * (x_end - x_star) + x_star
        x = torch.cat((torch.tensor([x_star]), x, torch.tensor([x_end])))
    else:
        raise ValueError('Unknown data type')
    return x


def interior(subdomain_idx, n=N_in, data_type='uniform'):
    x = gen_data(subdomain_idx, n, data_type).unsqueeze(1).double()
    cond = ff(x)
    return x.requires_grad_(True), cond

def left(subdomain_idx, n=N_b):
    x = gen_data(subdomain_idx, n) * torch.ones(n, 1).double()
    cond = exact(x)
    return x.requires_grad_(True), cond

def right(subdomain_idx, n=N_b):
    x = (gen_data(subdomain_idx, n) + subdomain_width) * torch.ones(n, 1).double()
    cond = exact(x)
    return x.requires_grad_(True), cond

# normalization layer
class NormalizeLayer(nn.Module):
    def __init__(self):
        super(NormalizeLayer, self).__init__()

    def forward(self, x):
        if x.numel() == 1:  
            return self.normalize_single_value(x)
        else:  
            min_val = torch.min(x)
            max_val = torch.max(x)
            c = torch.tensor(2 / (max_val - min_val), dtype=torch.float64)
            d = torch.tensor(-1 - 2 * min_val / (max_val - min_val), dtype=torch.float64)
            return (c * x + d).double()

    def normalize_single_value(self, x):
        subdomain_idx = int((x - a) / subdomain_width)
        subdomain_idx = min(max(subdomain_idx, 0), N_e - 1)  

        subdomain_min = a + subdomain_idx * subdomain_width
        subdomain_max = subdomain_min + subdomain_width

        c = torch.tensor(2 / (subdomain_max - subdomain_min), dtype=torch.float64)
        d = torch.tensor(-1 - 2 * subdomain_min / (subdomain_max - subdomain_min), dtype=torch.float64)
        return (c * x + d).double()

# DD-SNN model
class DD_SNN(nn.Module):
    def __init__(self, net_layers=layers, use_residual=False):
        super(DD_SNN, self).__init__()
        self.activation = nn.Tanh() # activation function
        self.norm_layer = NormalizeLayer()
        layers = []
        for i in range(len(net_layers)-1):
            if i < len(net_layers) - 2:
                layers.append(nn.Linear(net_layers[i], net_layers[i+1]).double())
                layers.append(self.activation)
            else:
                layers.append(nn.Linear(net_layers[i], net_layers[i+1], bias=False).double())
        self.net = nn.Sequential(*layers)


    def forward(self, x, return_hidden_layer=False):
        x = self.norm_layer(x) # normalization
        last_activation_out = None 

        for layer in self.net:
            x = layer(x)

            if isinstance(layer, nn.Tanh):
                last_activation_out = x

        if return_hidden_layer:
            return last_activation_out

        return x
    
    def get_hidden_layer_output(self, x):
        return self.forward(x, return_hidden_layer=True)

def gradients(u, x, order=1):
    if order == 1:
        return torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u),
                                   create_graph=True,
                                   only_inputs=True, )[0]
    else:
        return gradients(gradients(u, x), x, order=order - 1)
    
def compute_gradients(out, point):
    grad1 = []  
    grad2 = []  

    for i in range(subspace_dim):
        g1 = torch.autograd.grad(outputs=out[:, i], inputs=point,
                                 grad_outputs=torch.ones_like(out[:, i]),
                                 create_graph=True, retain_graph=True)[0]
        grad1.append(g1.squeeze().detach().numpy())

        g2 = torch.autograd.grad(outputs=g1, inputs=point,
                                 grad_outputs=torch.ones_like(g1),
                                 create_graph=False, retain_graph=True if i < subspace_dim - 1 else False)[0]
        grad2.append(g2.squeeze().detach().numpy())

    grad1_np = np.array(grad1).T
    grad2_np = np.array(grad2).T

    return grad1_np, grad2_np

# loss function
loss = nn.MSELoss()

def loss_interior(u, subdomain_idx):
    x, f = interior(subdomain_idx)
    u_in = u(x)
    return loss(gradients(u_in, x, 2) - lamb * u_in, f)

def loss_boundary(u, subdomain_idx):
    x_left, f_left = left(subdomain_idx)
    x_right, f_right = right(subdomain_idx)
    u_left = u(x_left)
    u_right = u(x_right)
    return loss(u_left, f_left) + loss(u_right, f_right)

def compute_error(net, exact_solution, x):
    u_pred = net(x).detach().numpy()
    u_exact = exact_solution(x).detach().numpy()
    relative_l2_error = np.sqrt(np.sum((u_pred - u_exact) ** 2)/np.sum(u_exact ** 2))
    max_error = np.max(np.abs(u_pred - u_exact))
    return max_error,relative_l2_error

# Solve the linear system using least squares
def solve_lstsq(A, f):
    c = 1.0
    e = 1e-6
    for i in range(len(A)):
        if A[i, :].max() == 0:
            ratio = c / (A[i, :].max()+e)
            A[i, :] *= ratio
            f[i] *= ratio
        else:
            ratio = c / A[i, :].max()
            A[i, :] *= ratio
            f[i] *= ratio

    w = lstsq(A, f)[0]
    return w

# Assemble the matrix for the linear system
def assemble_matrix(V,V_x,Lu,points):
    A_I = np.zeros([N_in * N_e, subspace_dim * N_e])    
    A_B = np.zeros([N_b * 2, subspace_dim * N_e])       
    A_C_0 = np.zeros([N_e - 1, subspace_dim * N_e])     
    A_C_1 = np.zeros([N_e - 1, subspace_dim * N_e])     
    F_I = np.zeros([N_in * N_e, 1])                     
    F_B = np.array([h1, h2]).reshape(-1, 1)             
    F_C_0 = np.zeros([N_e - 1, 1])                      
    F_C_1 = np.zeros([N_e - 1, 1])                      
    F = np.zeros([N_in * N_e + 2 + 2 * (N_e - 1), 1])  

    for i in range(N_e):

        A_I[i*N_in:(i+1)*N_in, i*subspace_dim:(i+1)*subspace_dim] = Lu[i] 
        F_I[i*N_in:(i+1)*N_in,:] = ff(points[i]).detach().numpy()

        if i < N_e - 1:
            #  C_0 continuity condition
            A_C_0[i, i*subspace_dim:(i+1)*subspace_dim] = V[i][-1:,:]
            A_C_0[i, (i+1)*subspace_dim:(i+2)*subspace_dim] = -1 * V[i+1][:1,:]

            #  C_1 continuity condition
            A_C_1[i:(i+1), i*subspace_dim:(i+1)*subspace_dim] = V_x[i][-1:,:]
            A_C_1[i:(i+1), (i+1)*subspace_dim:(i+2)*subspace_dim] = -1 * V_x[i+1][:1,:]

    # Assemble the boundary condition matrix A_B
    A_B[:1,:subspace_dim] = V[0][:1,:]
    A_B[-1,(N_e-1)*subspace_dim:(N_e)*subspace_dim] = V[-1][-1,:]

    # Assemble the linear system matrix
    A = np.vstack((A_I, A_B, A_C_0, A_C_1))
    F = np.vstack((F_I, F_B, F_C_0, F_C_1))
    return (A, F)

nets = [DD_SNN() for _ in range(N_e)]

tol_epochs = 0  # total number of epochs

startime1 = time.time()
for subdomain_idx, net in enumerate(nets):

    print(f"Training on subdomain {subdomain_idx + 1}: [{a + subdomain_idx * subdomain_width}, {a + (subdomain_idx + 1)* subdomain_width}]")

    params_to_optimize = [param for name, param in net.named_parameters() if "net.k" not in name]
    opt = torch.optim.Adam(params=params_to_optimize, lr=learning_rate)
    net.net[-1].weight = torch.nn.Parameter(torch.ones_like(net.net[-1].weight))

    x_eval = gen_data(subdomain_idx, h, data_type='uniform').unsqueeze(1).double()   # evaluation points

    # Subdomain initial training
    for i in range(epochs):
        opt.zero_grad()                                         
        l_interior = loss_interior(net, subdomain_idx)          # Interior point loss
        sub_loss = l_interior                                   # Subdomain total loss

        # Set the stopping criterion
        if i == 0:
            flag = sub_loss * eL 

        if sub_loss <= flag:
            tol_epochs += i+1
            L_infty_error, L2_error = compute_error(net, exact, x_eval)
            print(f"Epoch: {i + 1}, Loss: {sub_loss.item():.4f}, L_infty_error: {L_infty_error.item():.4f}, relative_l2_error: {L2_error.item():.4f}")
            print(f"Subdomain {subdomain_idx + 1} training stopped.")
            print()
            break

        # Output information
        if i+1 == 1:
            L_infty_error, L2_error = compute_error(net, exact, x_eval)
            print(f"Epoch: {i + 1}, Loss: {sub_loss.item():.4f}, L_infty_error: {L_infty_error.item():.4f}, relative_l2_error: {L2_error.item():.4f}")

        if (i+1) % (epochs/10) == 0 and i < epochs:
            L_infty_error, L2_error = compute_error(net, exact, x_eval)
            print(f"Epoch: {i + 1}, Loss: {sub_loss.item():.4f}, L_infty_error: {L_infty_error.item():.4f}, relative_l2_error: {L2_error.item():.4f}")

        sub_loss.backward()                                   
        opt.step()                                            

endtime1 = time.time()
print(f"Total training time: {endtime1 - startime1:.2f}s")

print(f"Total epochs: {tol_epochs}")

V = []
V_x=[]
V_xx=[]
Lu = []
points = []
for subdomain_idx, net in enumerate(nets):
    points.append(gen_data(subdomain_idx, N_in, data_type='uniform').requires_grad_(True).reshape(-1, 1))
    V.append(net.get_hidden_layer_output(points[subdomain_idx]))
    V_x_i, V_xx_i = compute_gradients(V[subdomain_idx], points[subdomain_idx])
    V_x.append(V_x_i)
    V_xx.append(V_xx_i)
    V[subdomain_idx] = V[subdomain_idx].detach().numpy()
    Lu.append(V_xx[subdomain_idx] - lamb * V[subdomain_idx])

startime2 = time.time()
A, F = assemble_matrix(V,V_x,Lu,points)
W = solve_lstsq(A, F)
endtime2 = time.time()
print(f"Matrix assembly time: {endtime2 - startime2:.2f}s")
W_tensor = torch.from_numpy(W).double().view(1,-1)
pre_solution = []  # Predicted solution
real_solution = [] # Real solution
abs_error = [] # Absolute error between predicted and real solution
for subdomain_idx, net in enumerate(nets):
    net.net[-1].weight.data = W_tensor[:,subdomain_idx*subspace_dim:(subdomain_idx+1)*subspace_dim]
    pre_solution.append(net(points[subdomain_idx].clone().detach()))
    real_solution.append(exact(points[subdomain_idx]))
    abs_error.append(torch.abs(pre_solution[subdomain_idx] - real_solution[subdomain_idx]))
print(f"Total time: {(endtime2 - startime2)+(endtime1-startime1):.2f}s")

# Concatenate all points data
all_points = np.concatenate([points[i].detach().numpy() for i in range(len(points))])

# Concatenate all predicted solution data
all_pre_solution = np.concatenate([pre_solution[i].detach().numpy() for i in range(len(pre_solution))])

# Concatenate all real solution data
all_real_solution = np.concatenate([real_solution[i].detach().numpy() for i in range(len(real_solution))])

# Concatenate all error data
all_abs_error = np.concatenate([abs_error[i].detach().numpy() for i in range(len(abs_error))])


# Plotting the results
fig_size = (9, 3)
dpi_val = 180


plt.figure(figsize=fig_size, dpi=dpi_val) 
plt.subplot(121)

plt.plot(all_points, all_real_solution, label='Real Solution',linestyle='-', color='red') 
plt.plot(all_points, all_pre_solution, label='Predicted Solution',linestyle='--', color='blue') 

plt.legend()  
plt.title('Global Solution Comparison')  
plt.xlabel('x')
plt.ylabel('u(x)')


plt.subplot(122)
plt.plot(all_points, all_abs_error)  
plt.title('Point-wise Errors')
plt.xlabel('x')
plt.ylabel('Abs-Error')
plt.yscale('log')  

plt.subplots_adjust(wspace=0.3)
plt.show()


# Compute L2 error for all data points
L2_error = np.sqrt(np.mean(np.square(all_abs_error)))
print(f'L2 error: {L2_error:.2e}')
print(f'Max error (l_inf): {all_abs_error.max():.2e}')
print(f"Total epochs: {tol_epochs}")

