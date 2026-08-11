import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal as mvn
from scipy.stats import beta

def sample_from_pdf_2d(pdf, x_bounds, y_bounds, n_samples):
    samples = []
    xmin, xmax = x_bounds
    ymin, ymax = y_bounds
    
    # Find max of pdf in bounding box (or approximate)
    try:
        xs = np.linspace(xmin, xmax, 200)
        ys = np.linspace(ymin, ymax, 200)
        X, Y = np.meshgrid(xs, ys)
        Z = np.array([[pdf((x, y)) for x in xs] for y in ys])
        M = Z.max()  # Upper bound

        while len(samples) < n_samples:
            x = np.random.uniform(xmin, xmax)
            y = np.random.uniform(ymin, ymax)
            u = np.random.uniform(0, M)
            if u < pdf(np.array((x, y))):   # accept
                samples.append([x, y])
    except:
        # Approximate max of pdf in bounding box
        xs = np.linspace(xmin, xmax, 200)
        ys = np.linspace(ymin, ymax, 200)
        grid = np.array([(x,y) for x in xs for y in ys])
        Z = pdf(grid)
        M = Z.max()

        while len(samples) < n_samples:
            x = np.random.uniform(xmin, xmax)
            y = np.random.uniform(ymin, ymax)
            u = np.random.uniform(0, M)
            if u < pdf(np.array([[x, y]]))[0]:   # batch size 1
                samples.append([x, y])
                         
    return np.array(samples)


# ----------------------------------------------------
# 1. Uniform PDF
# ----------------------------------------------------

def _pdf_uniform_masked_raw(x):
    vals = np.ones(x.shape[0])
    # Rectangular masks
    mask1 = (x[:, 0] >= 0.5) & (x[:, 0] <= 0.95) & (x[:, 1] >= 0.1) & (x[:, 1] <= 0.2)
    mask2 = (x[:, 0] >= 0.5) & (x[:, 0] <= 0.95) & (x[:, 1] >= 0.25) & (x[:, 1] <= 0.35)
    #mask4 = (x[:, 0] >= 0.85) & (x[:, 0] <= 0.9) & (x[:, 1] >= 0.9) & (x[:, 1] <= 0.95)
    # Circular mask: center (0.5,0.5), radius 0.1
    center = np.array([0.3, 0.8])
    r = 0.15
    d = np.linalg.norm(x - center, axis=1)
    mask3 = d <= r
    vals[mask1 | mask2 | mask3] = 0.0
    return vals

"""def _pdf_uniform_masked_raw(x):
    vals = np.ones(x.shape[0])
    # Rectangular masks
    mask1 = (x[:, 0] >= 0.5) & (x[:, 0] <= 0.95) & (x[:, 1] >= 0.1) & (x[:, 1] <= 0.3)
    mask2 = (x[:, 0] >= 0.5) & (x[:, 0] <= 0.95) & (x[:, 1] >= 0.4) & (x[:, 1] <= 0.6)
    # Circular mask: center (0.5,0.5), radius 0.1
    center = np.array([0.3, 0.8])
    r = 0.15
    d = np.linalg.norm(x - center, axis=1)
    mask3 = d <= r
    vals[mask1 | mask2 | mask3] = 0.0
    return vals"""

# ----------------------------------------------------
# 2. Single Gaussian PDF
# ----------------------------------------------------
mean = np.array([0.5, 0.5])
cov = np.array([[0.02, 0.0], [0.0, 0.02]])

def _pdf_gaussian_raw(x):
    return mvn.pdf(x, mean=mean, cov=cov)

# ----------------------------------------------------
# 3. Gaussian Mixture PDF
# ----------------------------------------------------
# Define the target distribution
mean1 = np.array([0.35, 0.38])
cov1 = np.array([
    [0.01, 0.004],
    [0.004, 0.01]
])
w1 = 0.6

mean2 = np.array([0.68, 0.25])
cov2 = np.array([
    [0.005, -0.003],
    [-0.003, 0.005]
])
w2 = 0.2

mean3 = np.array([0.56, 0.64])
cov3 = np.array([
    [0.008, 0.0],
    [0.0, 0.004]
])

w3 = 0.1

mean4 = np.array([0.22, 0.74])
cov4 = np.array([
    [0.01, 0.004],
    [0.004, 0.01]
])
w4 = 0.1


def _pdf_gmm_raw(x):
    return (w1 * mvn.pdf(x, mean1, cov1)
            + w2 * mvn.pdf(x, mean2, cov2)
            + w3 * mvn.pdf(x, mean3, cov3)
            + w4 * mvn.pdf(x, mean4, cov4))

# ----------------------------------------------------
# 4. Radial Exponential (decay from a hotspot)
# ----------------------------------------------------
center = np.array([0.5, 0.5])
lam = 10.0  # decay rate

def _pdf_radial_raw(x):
    r = np.linalg.norm(x - center, axis=1)
    return np.exp(-lam * r)

# ----------------------------------------------------
# 5. Beta Distribution-based PDF (skewed toward borders)
# ----------------------------------------------------
alpha_x, beta_x = 2, 5  # skew toward 0
alpha_y, beta_y = 5, 2  # skew toward 1

def _pdf_beta2d_raw(x):
    return beta.pdf(x[:, 0], alpha_x, beta_x) * beta.pdf(x[:, 1], alpha_y, beta_y)

# ----------------------------------------------------
# 6. Data-like / Heatmap-inspired PDF
# ----------------------------------------------------
def _pdf_data_like_raw(x):
    d = np.abs(x[:, 1] - x[:, 0])
    return np.exp(-(d**2) / 0.01)

# ----------------------------------------------------
# Utility: normalization over [0,1]^2
# ----------------------------------------------------
def normalize_pdf(pdf_func, num_grid=256):
    gx, gy = np.meshgrid(np.linspace(0, 1, num_grid), np.linspace(0, 1, num_grid))
    pts = np.vstack([gx.ravel(), gy.ravel()]).T
    vals = pdf_func(pts)
    vals = vals.reshape(gx.shape)
    dx = 1.0 / (num_grid - 1)
    dy = 1.0 / (num_grid - 1)
    Z = np.sum(vals) * dx * dy
    return lambda x: pdf_func(x) / Z

# ----------------------------------------------------
# Export normalized versions directly
# ----------------------------------------------------
pdf_gaussian = normalize_pdf(_pdf_gaussian_raw)
pdf_gmm = normalize_pdf(_pdf_gmm_raw)
pdf_radial = normalize_pdf(_pdf_radial_raw)
pdf_beta2d = normalize_pdf(_pdf_beta2d_raw)
pdf_data_like = normalize_pdf(_pdf_data_like_raw)
pdf_uniform = normalize_pdf(_pdf_uniform_masked_raw)
# ----------------------------------------------------
# Plotting if run as script
# ----------------------------------------------------
if __name__ == "__main__":


    pdfs = {
        "Uniform": pdf_uniform,
        "Gaussian": pdf_gaussian,
        "GMM": pdf_gmm,
        "Radial": pdf_radial,
        "Beta2D": pdf_beta2d,
        "Data-like": pdf_data_like,
    }

    num_grid = 200
    gx, gy = np.meshgrid(np.linspace(0, 1, num_grid), np.linspace(0, 1, num_grid))
    pts = np.vstack([gx.ravel(), gy.ravel()]).T

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.ravel()

    for i, (name, func) in enumerate(pdfs.items()):
        vals = func(pts).reshape(num_grid, num_grid)
        ax = axes[i]
        im = ax.contourf(gx, gy, vals, cmap="Reds")
        ax.set_title(name)
        ax.set_aspect("equal")
    
    plt.tight_layout()
    plt.show()

    vals = pdf_data_like(pts)
    print(vals.sum() * (1/num_grid)**2)
