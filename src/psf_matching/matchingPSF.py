import torch
import torch.nn.functional as F
import numpy as np
from tensorflow.python.kernel_tests.random.util import chi_squared


def mkmodel(im,dx,dy,sig,q,pa):
    """
    Create two dimensional Gaussian and apply convolution
    Args:
        im: image or initial psf (torch.tensor)
        dx: shift in x direction
        dy: shift in y direction
        sig: sigma of Gaussian distribution
        q: ellipticity of Gaussian distribution
        pa: position angle of Gaussian distribution

    Returns:
        model: convolved model (torch.tensor)
    """
    kernel = twodgauss(dx,dy,sig,q,pa,7)
    model = convolve_fft(im,kernel)

    return model

def twodgauss_grid(cen=7):
    x = torch.arange(0, cen * 2, dtype=torch.float32)
    y = x.unsqueeze(1)
    return x, y

X, Y = twodgauss_grid()


def twodgauss(dx, dy, sig, q, pa, cen):
    """
    Creates a 2D elliptical Gaussian kernel with safe parameter constraints.

    Args:
        dx: shift in x direction
        dy: shift in y direction
        sig: sigma of Gaussian distribution
        q: ellipticity of Gaussian distribution
        pa: position angle of Gaussian distribution
        cen: center of Gaussian distribution

    Returns:
        kernel: 2D Gaussian kernel (torch.tensor)
    """

    # Define positions
    x0 = cen + dx
    y0 = cen + dy
    # Calculate sigma x and y
    sigx = sig / torch.sqrt(q)
    sigy = sig * torch.sqrt(q)
    # Update position angle
    pa_rad = pa / 360.0 * torch.pi
    # Calculate coefficients
    a = torch.cos(pa_rad) ** 2 / sigx ** 2 + torch.sin(pa_rad) ** 2 / sigy ** 2
    b = 2 * (1 / sigx ** 2 - 1 / sigy ** 2) * torch.sin(pa_rad) * torch.cos(pa_rad)
    c = torch.sin(pa_rad) ** 2 / sigx ** 2 + torch.cos(pa_rad) ** 2 / sigy ** 2
    # Apply main residual
    z = a * (X - x0) ** 2 + b * (X - x0) * (Y - y0) + c * (Y - y0) ** 2
    g = torch.exp(-0.5 * z)
    # Normalize the Gaussian
    g = g / torch.sum(g)
    return g


def convolve(image, kernel):
    """
    Applies 2D convolution while conserving the flux with diagnostics
    """
    # print(
    #     f"Before kernel normalization - min: {kernel.min():.3f}, max: {kernel.max():.3f}, sum: {torch.sum(kernel):.3f}")
    # subtract background first -- I've found this to be extremely important in noisy images
    background = torch.min(image)
    image = image - background
    # Normalize kernel
    kernel = kernel / torch.sum(kernel)
    # print(
    #     f"After kernel normalization - min: {kernel.min():.3f}, max: {kernel.max():.3f}, sum: {torch.sum(kernel):.3f}")
    #
    # # Add channel dimensions
    kernel = kernel.unsqueeze(0).unsqueeze(0)
    image = image.unsqueeze(0).unsqueeze(0)

    # Ensure both are float32
    kernel = kernel.to(torch.float32)
    image = image.to(torch.float32)

    # Get image stats before convolution
    #print(f"Image before conv - min: {image.min():.3f}, max: {image.max():.3f}, sum: {torch.sum(image):.3f}")

    # Perform convolution
    conv = F.conv2d(image, kernel, padding='same').squeeze()

    #print(f"Conv before flux correction - min: {conv.min():.3f}, max: {conv.max():.3f}, sum: {torch.sum(conv):.3f}")

    # Calculate and apply flux correction
    flux_ratio = torch.sum(image) / torch.sum(conv)
    conv = conv * flux_ratio

    #print(f"Conv after flux correction - min: {conv.min():.3f}, max: {conv.max():.3f}, sum: {torch.sum(conv):.3f}")
    # Add back background
    return conv + background

def convolve_fft(image, kernel):
    """
    Simple FFT convolution with basic padding
    """
    # Normalize kernel
    kernel = kernel / torch.sum(kernel)

    # Simple padding of kernel to match image size
    padded_kernel = F.pad(kernel, (0, image.shape[1] - kernel.shape[1],
                                   0, image.shape[0] - kernel.shape[0]))

    # Center the kernel in the padded array
    roll_h = (image.shape[0] - kernel.shape[0]) // 2
    roll_w = (image.shape[1] - kernel.shape[1]) // 2
    padded_kernel = torch.roll(padded_kernel, shifts=(roll_h, roll_w), dims=(0, 1))

    # FFT convolution
    fft_1 = torch.fft.rfft2(image)
    fft_2 = torch.fft.rfft2(padded_kernel)
    return torch.fft.irfft2(fft_1 * fft_2)

def size_penalty(sig_k1, sig_k2, q1, q2):
    """
    Penalize large PSFs and kernels

    Args:
        sig_k1: kernel size 1 (torch.tensor)
        sig_k2: kernel size 2 (torch.tensor)
        q1: ellipticity of Gaussian distribution 1
        q2: ellipticity of Gaussian distribution 2
    """
    # Sum of all widths squared to penalize large values more heavily
    total_size = torch.sqrt(sig_k1**2 + q1**2 + sig_k2**2 + q2**2)
    return total_size

def log_likelihood(psf1, psf2, cen, params, noise_level1=torch.tensor(1e-3), noise_level2=torch.tensor(1e-3)):
    """
    Calculate the log likelihood function with the appropriate penalities

    Args:
        psf1: PSF 1 (torch.tensor)
        psf2: PSF 2 (torch.tensor)
        cen: center of Gaussian distribution
        params: parameters of the kernels (torch.tensor)
        noise_level1: noise level of PSF 1 (torch.tensor)
        noise_level2: noise level of PSF 2 (torch.tensor)

    Returns:
        log_likelihood: log likelihood function
    """
    # Unpack parameters
    dx1, dy1, sig_k1, q1, pa_k1, sig_k2, q2, pa_k2 = params
    # Image matching term with scale and offset
    kernel1 = twodgauss(dx1, dy1, sig_k1, q1, pa_k1, cen)
    kernel2 = twodgauss(0, 0, sig_k2, q2, pa_k2, cen)
    # Add image matching term but with small weight
    conv1 = convolve(psf1, kernel1)
    conv2 = convolve(psf2, kernel2)
    total_noise = torch.sqrt(noise_level1 ** 2 + noise_level2 ** 2)
    # Scale noise relative to signal strength
    signal_scale = 1/torch.max(torch.abs(conv2))  # use conv2 as reference
    effective_noise = total_noise * signal_scale
    if total_noise > 1e-5:
        weighted_residual = (conv1 - conv2) / effective_noise
    else:  # Don't add noise because it will just inject numerical instability and the image is basically noise free
        weighted_residual = (conv1 - conv2)
    n_pixels = torch.numel(weighted_residual)
    img_variance = torch.var(psf2)  # using img2 as reference since it's unscaled
    # Get all loss components
    image_match_loss = torch.sum(weighted_residual ** 2) / (n_pixels * img_variance)
    size_penalty_loss = size_penalty(sig_k1, sig_k2, q1, q2)
    l1_reg = torch.sum(torch.abs(params))
    l2_reg = torch.sum(params ** 2)
    size_scale = signal_scale**2

    # Scale up regularization to also be meaningful
    reg_scale = 0.05 * image_match_loss / (l1_reg + l2_reg)  # 5% of image match loss

    # Keep the small weights
    l1_strength = 1e-3
    l2_strength = 1e-1

    regularization = reg_scale * (l1_strength * l1_reg + l2_strength * l2_reg)
    print(f"Image match loss: {image_match_loss}")
    print(f"Regularization loss: {regularization}")
    print(f"Size penalty loss: {size_scale * size_penalty_loss}")
    total_loss = image_match_loss + size_scale * size_penalty_loss + regularization
    # s
    return total_loss


def fit_gaussian_to_psf(psf, cen):
    """
    Fit a 2D Gaussian to a PSF using moment analysis

    Args:
        psf: The PSF image (torch.tensor)
        cen: Center value used in twodgauss

    Returns:
        dx, dy, sig, q, pa: Fitted parameters
    """
    # Normalize PSF
    psf_norm = psf / torch.sum(psf)

    # Create coordinate grids
    y, x = torch.meshgrid(torch.arange(psf.shape[0], dtype=torch.float32),
                          torch.arange(psf.shape[1], dtype=torch.float32))

    # Find centroid (dx, dy)
    x_mean = torch.sum(x * psf_norm)
    y_mean = torch.sum(y * psf_norm)
    dx = x_mean - cen
    dy = y_mean - cen

    # Central moments
    mu_xx = torch.sum((x - x_mean) ** 2 * psf_norm)
    mu_yy = torch.sum((y - y_mean) ** 2 * psf_norm)
    mu_xy = torch.sum((x - x_mean) * (y - y_mean) * psf_norm)

    # Calculate position angle
    pa = torch.atan2(2 * mu_xy, mu_xx - mu_yy)
    pa = pa * 180 / torch.pi
    if pa < 0:
        pa += 360

    # Calculate semi-major and semi-minor axes
    tmp = torch.sqrt(4 * mu_xy ** 2 + (mu_xx - mu_yy) ** 2)
    sig_maj = torch.sqrt(0.5 * (mu_xx + mu_yy + tmp))
    sig_min = torch.sqrt(0.5 * (mu_xx + mu_yy - tmp))

    # Convert to sig and q parameters
    sig = torch.sqrt(sig_maj * sig_min)
    q = (sig_min / sig_maj) ** 2
    if torch.isnan(q):
        q = 1
    if torch.isnan(sig):
        sig = 1
    # Ensure parameters are within bounds
    sig = torch.clamp(sig, 0.01, 1.0)
    q = torch.clamp(q, 0.01, 1.0)

    return dx, dy, sig, q, pa

class LangevinOptimizer:
    """
    Class for Langevin Dynamics optimizer

    """
    def __init__(self, img1, img2, im1_noise, im2_noise, cen=7, n_steps=10000, step_size=2e-3, temperature=1e-2, noise_scale=1e-2, verbose=True):
        """
        Initialize the optimizer
        Args:
            img1: image or initial psf (torch.tensor)
            img2: image or initial psf (torch.tensor)
            im1_noise: noise level of PSF 1 (float)
            im2_noise: noise level of PSF 2 (float)
            cen: center of Gaussian distribution
            n_steps: number of steps
            step_size: step size (learning rate)
            temperature: Langevin temperature
            noise_scale: noise level in Langevin Optimizer
            verbose: boolean determining outputs (default True)
        """
        self.img1 = img1
        self.img2 = img2
        self.img1_noise = torch.tensor(im1_noise)
        self.img2_noise = torch.tensor(im2_noise)
        self.cen = cen
        self.n_steps = n_steps
        self.step_size = step_size
        self.initial_temperature = temperature
        self.min_temperature = 1e-4  # minimum temperature for LD
        self.temperature = temperature
        self.noise_scale = noise_scale
        self.cycle_length = torch.tensor(500)  # Length of annealing cycle
        self.verbose = verbose

        # Parameter bounds
        self.bounds = {
            'dx1': (-2.5, 2.5),
            'dy1': (-2.5, 2.5),
            # Kernel 1
            'sig_k1': (0.01, 2.0),
            'q1': (0.01, 1.0),
            'pa_k1': (0.0, 360.0),
            # Kernel 2
            'sig_k2': (0.01, 2.0),
            'q2': (0.01, 1.0),
            'pa_k2': (0.0, 360.0)
        }




    def initialize_parameters(self):
        """
        Initialize the parameters to a simple Gaussian distribution with no ellipticity
        Returns:
            parameters (torch.tensor)
        """
        # Fit Gaussian to PSF2 for kernel1
        dx1, dy1, sig1, q1, pa1 = fit_gaussian_to_psf(self.img2, self.cen)

        # Fit Gaussian to PSF1 for kernel2
        _, _, sig2, q2, pa2 = fit_gaussian_to_psf(self.img1, self.cen)
        # Note: we keep dx2=dy2=0 as per your twodgauss usage

        params = torch.tensor([
            dx1, dy1,
            sig1, q1, pa1,
            sig2, q2, pa2
        ], dtype=torch.float32, requires_grad=True)
        print(params)
        return params


    def apply_bounds(self, params):
        """
        Apply constraints:
        1. position angle must be within 360 degrees
        2. bounds defined in __init__ for each parameter

        Args:
            params: initial parameters (torch.tensor)

        Returns:
            constrained parameters (torch.tensor)
        """
        names = ['dx1', 'dy1',
                 'sig_k1', 'q1', 'pa_k1',
                 'sig_k2', 'q2', 'pa_k2']

        constrained_params = []
        for param, name in zip(params, names):
            if 'pa' in name:
                # Handle position angles differently
                constrained = (torch.atan2(torch.sin(param), torch.cos(param)) + np.pi) * 360 / np.pi
            else:
                # Regular sigmoid bounds for other parameters
                lower, upper = self.bounds[name]
                range_size = upper - lower
                constrained = lower + range_size * torch.sigmoid(param)
            constrained_params.append(constrained)

        params = torch.stack(constrained_params)
        return params

    def get_temperature(self, step, cycle_length=torch.tensor(500)):
        # Overall decay
        base_temp = self.initial_temperature * (0.99 ** (step // 100))
        # Add cyclic component
        cycle_step = torch.tensor(step % cycle_length)
        cos_factor = 0.5 * (1 + torch.cos(torch.pi * cycle_step / cycle_length))
        temp_range = base_temp - self.min_temperature

        return self.min_temperature + temp_range * cos_factor

    def optimize(self):
        """
        Run Langevin optimization using RMSprop

        Returns:
            best_params (torch.tensor)
            best_loss (float)
        """
        params = self.initialize_parameters()
        optimizer = torch.optim.Adam([params],
                                     lr=self.step_size,  # keep your current step size initially
                                     betas=(0.9, 0.999),  # default momentum parameters
                                     eps=1e-8)  # slightly larger eps for stability
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.cycle_length,  # cycle length
            eta_min=1e-6  # minimum learning rate
        )
        # Initialization
        best_loss = float('inf')
        best_params = None
        recovery_threshold = 1.5  # if loss is 50% higher than best, reset
        steps_since_best = 0
        max_steps_recovery = 100  # wait this many steps before trying recovery
        # Go through number of steps
        for step in range(self.n_steps):
            optimizer.zero_grad()
            # Unpack both returns from apply_bounds
            constrained_params = self.apply_bounds(params)
            loss = log_likelihood(
                self.img1, self.img2, self.cen,
                constrained_params, self.img1_noise, self.img2_noise
            )
            if torch.isnan(loss):  # Check for NaN
                print(f"NaN loss at step {step}")
                print("Parameters:", constrained_params)
                break
            loss.backward()  # Back propogation
            torch.nn.utils.clip_grad_norm_([params], max_norm=0.1)  # Clip gradients
            noise = torch.randn_like(params) * np.sqrt(2 * self.temperature * self.step_size) * self.noise_scale
            self.temperature = self.get_temperature(step, self.cycle_length)
            with torch.no_grad():
                params.grad += noise / self.step_size
            optimizer.step()  # Update parameters
            scheduler.step(loss)
            current_loss = loss.item()
            # Check for improvement
            if current_loss < best_loss:
                best_loss = current_loss
                best_params = constrained_params.detach().clone()
                steps_since_best = 0
            else:
                steps_since_best += 1
                # Check if we need recovery
                if (steps_since_best > max_steps_recovery and
                        loss > best_loss * recovery_threshold):
                    # Reset to best parameters
                    params.data = best_params.clone()
                    # Optionally reset optimizer state
                    optimizer = torch.optim.Adam([params], lr=self.step_size, betas=(0.9, 0.999), eps=1e-7)
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                                            T_max=250,  # cycle length
                                                                            eta_min=1e-6  # minimum learning rate
                                                                            )
                    steps_since_best = 0
            if step % 100 == 0 and self.verbose:
                print(f"Step {step}: Loss = {current_loss:.6f}, Best = {best_loss:.6f}")

        return best_params, best_loss  # Returns tuple of (params, sig_target_maj)


def optimize_psf_langevin(img1, img2, img1_noise, img2_noise, cen=7, n_steps=1000):
    """Wrapper function for easy use"""
    optimizer = LangevinOptimizer(img1, img2, img1_noise, img2_noise, cen, n_steps)
    best_params, best_loss = optimizer.optimize()
    return best_params, best_loss

def twodgauss_np(dx, dy, sig, q, pa, cen):
    """
    Creates a 2D elliptical Gaussian kernel. This is identical to the torch implementation but with numpy for plotting purposes.
    """
    # Create coordinate grid centered on the Gaussian
    x = np.arange(0, cen * 2, dtype=np.float32)
    y = x[:,np.newaxis]

    x0 = cen + dx
    y0 = cen + dy

    # Calculate sigma components
    sigx = sig / np.sqrt(q)
    sigy = sig * np.sqrt(q)

    pa_rad = pa / 180.0 * np.pi  # Convert position angle to radians

    # Compute Gaussian parameters
    a = np.cos(pa_rad) ** 2 / sigx ** 2 + np.sin(pa_rad) ** 2 / sigy ** 2
    b = 2 * (1 / sigx ** 2 - 1 / sigy ** 2) * np.sin(pa_rad) * np.cos(pa_rad)
    c = np.sin(pa_rad) ** 2 / sigx ** 2 + np.cos(pa_rad) ** 2 / sigy ** 2

    # Calculate the 2D Gaussian
    z = a * (x - x0) ** 2 + b * (x - x0) * (y - y0) + c * (y - y0) ** 2
    g = np.exp(-0.5 * z)

    # Normalize the Gaussian
    g = g / np.sum(g)

    return g

def main():
    """
    Run simple test for profiling purposes
    """
    size = 7  # size of psf image == 2 * size
    noise_level = 1e-3  # Adjust this value to control noise amount

    psf1 = torch.tensor(twodgauss_np(0, 0, 1, 1, 0, cen=size), dtype=torch.float64)
    noise1 = noise_level * torch.randn_like(psf1)
    psf1 = psf1 + noise1
    psf2 = torch.tensor(twodgauss_np(0, 0, 1., 1, 0, cen=size), dtype=torch.float64)
    noise2 = noise_level * torch.randn_like(psf2)
    psf2 = psf2 + noise2

    best_params = optimize_psf_langevin(psf1, psf2, img1_noise=noise_level, img2_noise=noise_level, n_steps=1000)
    return best_params

if __name__ == "__main__":
    import torch.profiler

    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
            profile_memory=True
    ) as prof:
        main()