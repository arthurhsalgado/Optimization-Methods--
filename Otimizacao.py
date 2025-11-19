import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
'''
def function(x, y):
    F1 =  100*(y-x**2)**2 + (1-x)**2
    return F1

def function_grad(x, y):
    dfx = -400*x*(y - x**2) - 2*(1 - x)
    dfy = 200*(y - x**2)
    return np.array([dfx, dfy])

def function_hess(x, y):
    h11 = 1200*x**2 - 400*y + 2
    h12 = -400*x
    h21 = -400*x
    h22 = 200
    return np.array([[h11, h12],
                     [h21, h22]])

def f_vec(v):
    return function(v[0], v[1])

def grad_vec(v):
    return function_grad(v[0], v[1])
'''
# Função Quadratica 
def function(x, y):
    F1 =  3*x**2+2*x*y+4*y**2
    return F1

def function_grad(x, y):
    dfx = 6*x+2*y
    dfy = 2*x+8*y
    return np.array([dfx, dfy])

def function_hess(x, y):
    h11 = 6
    h12 = 2
    h21 = 2
    h22 = 8
    return np.array([[h11, h12],
                     [h21, h22]])

def f_vec(v):
    return function(v[0], v[1])

def grad_vec(v):
    return function_grad(v[0], v[1])



'''
# Método de Newton

def newton_minimize(x0, tol=1e-6, max_iter=20):
    x = np.array(x0, dtype=float)
    trajectory = []          
    trajectory.append(x.copy())
    count_k_newton = 0
    for k in range(max_iter):
        g = function_grad(x[0], x[1])
        H = function_hess(x[0], x[1])

        dx = np.linalg.solve(H, g)
        x = x - dx
        count_k_newton +=1
        trajectory.append(x.copy())

        if np.linalg.norm(dx) < tol:
            break

    return x, count_k_newton, np.array(trajectory)

ponto_min, passos, traj = newton_minimize([3, 5])
print("Mínimo encontrado:", ponto_min)
print("Passos:", passos)

# Criar grade (grid)
xlist = np.linspace(-5, 5, 400)
ylist = np.linspace(-10, 10, 400)
X, Y = np.meshgrid(xlist, ylist)
Z = function(X, Y)

plt.figure(figsize=(10, 7))

# Curvas de nível
plt.contour(X, Y, Z, levels=np.logspace(-1, 3, 20), cmap='viridis')

# Trajetória
plt.plot(traj[:, 0], traj[:, 1], 'ro-', label='Trajetória')

# Ponto inicial
plt.plot(traj[0, 0], traj[0, 1], 'bo', markersize=10, label='Ponto inicial')

# Ponto final
plt.plot(ponto_min[0], ponto_min[1], 'gs', markersize=10, label='Mínimo encontrado')

plt.title("Trajetória do Método de Newton na Função de Rosenbrock")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)

plt.show()
'''
'''
# Método do Aclive Máximo

def steepest_descent_brent(f, grad_f, x0, tol=1e-6, max_iter=50):
    x = np.array(x0, dtype=float)
    trajectory = [x.copy()]

    for k in range(max_iter):
        g = grad_f(x)
        d = -g  # direção de maior declive

        phi = lambda a: f(x + a*d)   # f(a) = f(x + a d)

        res = minimize_scalar(phi)
        alpha = res.x

        x_new = x + alpha*d
        trajectory.append(x_new.copy())

        if np.linalg.norm(x_new - x) < tol:
            break

        x = x_new

    return x, k+1, np.array(trajectory)

xmin, passos, traj = steepest_descent_brent(f_vec, grad_vec, x0=[-1.5, 2])
print("Min encontrado:", xmin)
print("Passos:", passos)

'''

# Método dos Gradientes Conjugados


# Método de Levenberg-Marquardt

