import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import io
import cv2
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
import matplotlib

# Non-interactive backend
matplotlib.use('Agg')

class DualStreamExplainer:
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None
        self.hooks = []
        
        # Target the final stage of the forensic net (ConvNeXt)
        target_layer = self.model.forensic_net.stages[-1]
        self.hooks.append(target_layer.register_forward_hook(self.save_activation))
        self.hooks.append(target_layer.register_full_backward_hook(self.save_gradient))

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_maps(self, artifacts, w2v_input, target_class):
        self.model.eval()
        self.model.zero_grad()
        
        # Enable grads for input just in case
        w2v_input.requires_grad = True
        
        output = self.model(artifacts, w2v_input)
        score = output[0, target_class]
        score.backward()
        
        # Grad-CAM Logic
        grads = self.gradients
        acts = self.activations
        grad_2 = grads.pow(2)
        grad_3 = grads.pow(3)
        alpha_denom = 2 * grad_2 + (acts * grad_3).sum(dim=(2,3), keepdim=True)
        alpha = grad_2 / (alpha_denom + 1e-8)
        weights = (alpha * F.relu(grads)).sum(dim=(2,3), keepdim=True)
        cam_map = (weights * acts).sum(dim=1, keepdim=True)
        cam_map = F.relu(cam_map)
        
        # Physics Map
        physics_time_map = cam_map.squeeze().mean(dim=0).cpu().detach().numpy()
        
        # Bio Map (Input Gradients from W2V)
        bio_grads = w2v_input.grad.data.abs().cpu().numpy().squeeze()
        
        return physics_time_map, bio_grads

    def cleanup(self):
        for h in self.hooks: h.remove()


def generate_sonixnet_heatmap_bytes(waveform, phys_map, bio_map) -> io.BytesIO:
    """
    Generates the visual representation of the audio analysis.
    """
    colors = [
        (0.0, "#0055ff"), (0.25, "#00d4ff"), (0.5, "#ffee00"),
        (0.75, "#ff5500"), (1.0, "#ff0000")
    ]
    cmap = LinearSegmentedColormap.from_list("forensix_modern", colors, N=256)
    
    waveform = waveform.squeeze().cpu().numpy()
    
    # --- Normalization and Resize Logic ---
    if isinstance(phys_map, np.ndarray):
        if phys_map.ndim == 0: phys_map = np.ones(len(waveform)) * phys_map.item()
        elif phys_map.ndim == 2: phys_map = phys_map.mean(axis=0)
        
        if len(phys_map) != len(waveform):
            phys_resized = cv2.resize(phys_map[np.newaxis, :], (len(waveform), 1), interpolation=cv2.INTER_LINEAR).flatten()
        else:
            phys_resized = phys_map.copy()
    else:
        phys_resized = np.ones(len(waveform)) * 0.5
    
    if bio_map is None or len(bio_map) == 0:
        bio_smooth = np.ones(len(waveform)) * 0.5
    else:
        if len(bio_map) != len(waveform):
            bio_map = cv2.resize(bio_map[np.newaxis, :], (len(waveform), 1), interpolation=cv2.INTER_LINEAR).flatten()
        win = max(1, int(16000 * 0.05)) # Assuming 16k SR
        if win < len(bio_map):
            kernel = np.ones(win) / win
            bio_smooth = np.convolve(bio_map, kernel, mode='same')
        else:
            bio_smooth = bio_map.copy()

    def _robust_norm(x):
        x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        if x.max() - x.min() < 1e-6: return np.ones_like(x) * 0.5
        q25, q75 = np.percentile(x, [25, 75])
        iqr = q75 - q25
        if iqr < 1e-6: lower, upper = np.percentile(x, [2, 98])
        else: lower, upper = q25 - 1.5 * iqr, q75 + 1.5 * iqr
        x_clipped = np.clip(x, lower, upper)
        return (x_clipped - x_clipped.min()) / (x_clipped.max() - x_clipped.min() + 1e-8)

    phys_norm = _robust_norm(phys_resized)
    bio_norm = _robust_norm(bio_smooth)
    combined = 0.6 * phys_norm + 0.4 * bio_norm
    
    # Handle Silent Audio
    waveform_max = np.abs(waveform).max()
    if waveform_max < 1e-6:
        waveform_scaled = waveform + np.random.randn(len(waveform)) * 0.01
        waveform_max = np.abs(waveform_scaled).max()
    else:
        waveform_scaled = waveform.copy()
    waveform_norm = waveform_scaled / (waveform_max + 1e-6) * 0.8
    
    # Downsampling for plotting performance
    target_points = 2000
    current_len = len(waveform_norm)
    if current_len > target_points:
        step = current_len // target_points
        n_chunks = current_len // step
        trim_len = n_chunks * step
        y_chunks = waveform_norm[:trim_len].reshape(n_chunks, step)
        c_chunks = combined[:trim_len].reshape(n_chunks, step)
        y_env = np.array([y_chunks[i, np.argmax(np.abs(y_chunks[i]))] for i in range(n_chunks)])
        c_env = c_chunks.mean(axis=1)
    else:
        y_env = waveform_norm
        c_env = combined

    # Plotting
    x = np.arange(len(y_env))
    fig, ax = plt.subplots(figsize=(14, 4), dpi=150)
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    
    norm = Normalize(vmin=0.0, vmax=1.0)
    segments = []
    colors_list = []
    
    for i in range(len(x)):
        amp = np.abs(y_env[i])
        if amp > 1e-6:
            segments.append([(x[i], -amp), (x[i], amp)])
            colors_list.append(cmap(c_env[i]))
    
    if not segments:
         segments.append([(0, -0.1), (0, 0.1)])
         colors_list.append(cmap(0.5))

    lc = LineCollection(segments, colors=colors_list, linewidths=2.0, alpha=0.9)
    ax.add_collection(lc)
    
    ax.set_xlim(-len(x)*0.02, len(x)*1.02)
    ax.set_ylim(-1.0, 1.0)
    ax.set_xlabel('Time (samples)', fontsize=11)
    ax.set_ylabel('Amplitude', fontsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label('Suspicion Level', rotation=270, labelpad=15)
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0.3, facecolor='white', dpi=150)
    buf.seek(0)
    plt.close(fig)
    return buf